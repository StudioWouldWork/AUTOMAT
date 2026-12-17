"""Command line: `automat` schema, bench, viz, memory, mixer, markets, game and dialogue."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _schema_export(args: argparse.Namespace) -> int:
    from automat.schema.events import json_schema

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_schema(), indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


def _bench_surprise(args: argparse.Namespace) -> int:
    from automat.bench import BenchConfig, run_bench

    run = run_bench(BenchConfig.load(args.config))
    print(run.path)
    return 0


def _bench_segmentation(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    import numpy as np

    from automat.bench import RunFolder
    from automat.bench.segmentation import (
        as_dicts,
        boundary_table,
        emllm_boundaries,
        score_boundaries,
        score_table,
        score_trace,
    )

    run = RunFolder(Path(args.run))
    results = {}
    for path in args.human:
        ref = json.loads(Path(path).read_text(encoding="utf-8"))
        traces = run.traces(ref["clip"])
        controls = [t for t in traces if t.model in args.control]
        scores = [
            score_trace(
                t,
                np.array(ref["agreement"]),
                np.array(ref["boundaries"]),
                start=ref["start"],
                end=ref["end"],
                controls=controls,
            )
            for t in traces
        ]
        print(f"{ref['clip']} vs {ref['source']}: {len(ref['boundaries'])} boundaries")
        print(score_table(scores))
        # EM-LLM's rule on every surprisal curve (unit bits), cut where it would cut episodes
        cuts = [
            score_boundaries(
                t.model,
                t.t[emllm_boundaries(t.value)],
                np.array(ref["boundaries"]),
                start=ref["start"],
                end=ref["end"],
            )
            for t in traces
            if t.unit == "bits"
        ]
        print("EM-LLM rule (surprisal > mean + 1 sd of the values before it):")
        print(boundary_table(cuts))
        results[Path(path).stem] = {
            "reference": ref["source"],
            "scores": as_dicts(scores),
            "emllm": [asdict(c) for c in cuts],
        }
    out = run.path / "segmentation.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(out)
    return 0


def _bench_recall(args: argparse.Namespace) -> int:
    from dataclasses import replace

    import numpy as np

    from automat.bench import RunFolder
    from automat.bench.recall import (
        StoryRecall,
        as_dicts,
        build_story_recalls,
        cut_table,
        onset_values,
        pooled,
        recall_table,
        score_curve,
        score_cuts,
    )
    from automat.bench.segmentation import emllm_boundaries

    run = RunFolder(Path(args.run))
    cache = run.path / "recall"
    stories = [json.loads(x) for x in Path(args.stories).read_text(encoding="utf-8").splitlines()]
    recalls = [json.loads(x) for x in Path(args.recalls).read_text(encoding="utf-8").splitlines()]
    names = sorted({r["story"] for r in recalls})
    if not all((cache / f"{n}.npz").exists() for n in names) or args.rebuild:
        cache.mkdir(exist_ok=True)
        for n, s in build_story_recalls(stories, recalls).items():
            assert s.similarity is not None and s.order is not None
            np.savez(
                cache / f"{n}.npz",
                onsets=s.onsets,
                n_words=s.n_words,
                recalled=s.recalled,
                similarity=s.similarity,
                order=s.order,
            )
    story = {}
    for n in names:
        z = np.load(cache / f"{n}.npz")
        story[n] = StoryRecall(
            n,
            z["onsets"],
            z["n_words"],
            z["recalled"],
            z["similarity"],
            order=z.get("order"),
        )
        if args.judge:
            jpath = cache / f"{n}.judge.npy"
            if not jpath.exists():
                from automat.bench.recall import judge_recalls

                lines = next(x for x in stories if x["id"] == n)["lines"]
                own = [r["text"] for r in recalls if r["story"] == n]
                np.save(jpath, judge_recalls([ln["text"] for ln in lines], own))
            story[n] = replace(story[n], recalled=np.load(jpath) > 0)
        s = story[n]
        print(
            f"{n}: {s.recalled.shape[0]} recalls, {s.recalled.shape[1]} sentences, "
            f"{s.rate.mean():.2f} recalled on average, split-half {s.split_half():.2f}"
        )
    per_model: dict[str, list[tuple[object, object]]] = {}
    cuts = []
    for n, s in story.items():
        traces = run.traces(n)
        for t in traces:
            ctl = [
                onset_values(c, s.onsets)
                for c in traces
                if c.model in args.control and c.model != t.model
            ]
            st = replace(s, extra=np.column_stack(ctl)) if ctl else s
            per_model.setdefault(t.model, []).append(
                score_curve(t.model, onset_values(t, s.onsets), st)
            )
            if t.unit == "bits":
                cuts.append(score_cuts(f"{t.model} (EM-LLM)", t.t[emllm_boundaries(t.value)], s))
    for path in args.human or []:
        ref = json.loads(Path(path).read_text(encoding="utf-8"))
        if ref["clip"] in story:
            s = story[ref["clip"]]
            agree = np.asarray(ref["agreement"], dtype=np.float64)
            from automat.surprise.base import Trace

            tr = Trace(
                ref["clip"],
                f"people {Path(path).stem}",
                "",
                "audio",
                "share",
                np.arange(len(agree)) + 0.5,
                agree,
            )
            per_model.setdefault(tr.model, []).append(
                score_curve(tr.model, onset_values(tr, s.onsets), s)
            )
            cuts.append(score_cuts(f"people {Path(path).stem}", np.asarray(ref["boundaries"]), s))
    scores = []
    for _model, rows in sorted(per_model.items()):
        scores += [r[0] for r in rows]
        if len(rows) > 1:
            scores.append(pooled([r[0] for r in rows], [r[1] for r in rows]))  # pyright: ignore
    print(recall_table(scores))  # pyright: ignore
    print(cut_table(cuts))
    out = run.path / ("recall.judge.json" if args.judge else "recall.json")
    out.write_text(
        json.dumps({"curves": as_dicts(scores), "cuts": as_dicts(cuts)}, indent=2), encoding="utf-8"
    )  # pyright: ignore
    print(out)
    return 0


def _viz_timeline(args: argparse.Namespace) -> int:
    from automat.bench import RunFolder
    from automat.viz import timeline_figure, write_timeline

    run = RunFolder(Path(args.run))
    clips = run.manifest()["clips"]
    targets = [args.clip] if args.clip else list(clips)
    for cid in targets:
        meta = clips[cid]
        fig = timeline_figure(
            run.traces(cid),
            title=f"{cid} · {run.path.name}",
            audio=Path(meta["audio"]) if meta.get("audio") else None,
            replay=Path(meta["replay"]) if meta.get("replay") else None,
        )
        print(write_timeline(fig, run.path / "figures" / f"{cid}.timeline.html"))
    return 0


def _memory(args: argparse.Namespace) -> int:
    from automat.memory.cli import main as memory_main

    memory_main(args.rest)
    return 0


def _mixer_run(args: argparse.Namespace) -> int:
    from automat.mixer import MixerRunConfig, run_mixer

    path = run_mixer(MixerRunConfig.load(args.config))
    print((path / "summary.md").read_text(encoding="utf-8"))
    print(path)
    return 0


def _markets_fetch(args: argparse.Namespace) -> int:
    import time as _t

    from automat.markets.manifold import fetch_bets, fetch_markets

    root = Path(args.data)
    since = int(_t.mktime(_t.strptime(args.since, "%Y-%m-%d")) * 1000)
    ms = fetch_markets(root / "markets.jsonl", since, args.min_bettors)
    for m in ms:
        fetch_bets(m["id"], root / "bets")
    print(f"{len(ms)} markets in {root}")
    return 0


def _markets_backtest(args: argparse.Namespace) -> int:
    from automat.markets.backtest import BacktestConfig, run
    from automat.markets.gate import GateConfig

    gate = GateConfig(capacity=args.capacity, explore=args.explore)
    path = run(
        BacktestConfig(
            data=args.data,
            out=args.out,
            frac=args.frac,
            edge=args.edge,
            train_share=args.train_share,
            gate=gate,
        )
    )
    print((path / "summary.md").read_text(encoding="utf-8"))
    print(path)
    return 0


def _game_record(args: argparse.Namespace) -> int:
    from automat.game.record import RecordConfig, record

    cfg = RecordConfig(
        rom=args.rom,
        out=args.out,
        steps=args.steps,
        seed=args.seed,
        frame_every=args.frame_every,
        start_state=args.start_state,
    )
    print(record(cfg))
    return 0


def _game_repeat(args: argparse.Namespace) -> int:
    from automat.game.repeat import RepeatConfig, run_repeats

    cfg = RepeatConfig(
        rom=args.rom,
        start_state=args.start_state,
        out=args.out,
        repeats=args.repeats,
        seeds=args.seeds,
        options=args.options,
    )
    out = run_repeats(cfg)
    print((out / "summary.md").read_text())
    return 0


def _game_first(args: argparse.Namespace) -> int:
    from automat.game.first import FirstConfig, first_journey

    cfg = FirstConfig(
        rom=args.rom, out=args.out, steps=args.steps, seed=args.seed, until=args.until,
        goal_map=args.goal_map, horizon=args.horizon, partner=args.partner,
    )  # fmt: skip
    s = first_journey(cfg)
    print(json.dumps({k: s[k] for k in ("ended_by", "badges", "maps", "step", "seconds")}))
    return 0


def _game_hive(args: argparse.Namespace) -> int:
    from automat.game.first import FirstConfig
    from automat.game.hive import hive

    cfg = FirstConfig(
        rom=args.rom, out=args.out, steps=args.steps, until=args.until, horizon=args.horizon,
        partner=args.partner, sync_every=args.sync_every, memory_mb=args.memory_mb,
        prune_every=args.prune_every,
    )  # fmt: skip
    s = hive(cfg, args.bodies)
    print(json.dumps({k: s[k] for k in ("bodies", "rounds", "ended_by", "seconds")}))
    return 0


def _game_deep(args: argparse.Namespace) -> int:
    from automat.game.deep import DeepConfig, deep_journey

    cfg = DeepConfig(
        rom=args.rom,
        out=args.out,
        steps=args.steps,
        seed=args.seed,
        goal_map=args.goal_map,
        partner=args.partner,
        partner_every=args.partner_every,
        partner_news_z=args.partner_news_z,
        partner_conf_at=args.partner_conf_at,
        flip_at=args.flip_at,
        news_z=args.news_z,
        mode=args.mode,
        drive_every=args.drive_every,
        replay=args.replay,
        until=args.until,
    )
    s = deep_journey(cfg)
    print(json.dumps({k: v for k, v in s.items() if k != "config"}, indent=1))
    return 0


def _game_journey(args: argparse.Namespace) -> int:
    from automat.game.journey import JourneyConfig, grow_then_bare, journey

    cfg = JourneyConfig(
        rom=args.rom,
        start_state=args.start_state,
        out=args.out,
        goal_map=args.goal_map,
        options=args.options,
        seed=args.seed,
        data=args.data,
        macros=not args.no_macros,
        jepa=args.jepa,
        jepa_online=args.jepa_online,
        places=args.places,
        place_threshold=args.place_threshold,
        merge_places=not args.no_merge,
        blank_player=not args.keep_sprite,
        audio=args.audio,
        senses_cut=args.senses_cut,
        errands=args.errands,
        story_signal=args.story_signal,
        battle_blind=args.battle_blind,
        raw_buttons=args.raw_buttons,
        explore=not args.no_explore,
        navigator=args.navigator,
        slow_silent=args.slow_silent,
        partner=args.partner,
        partner_every=args.partner_every,
        partner_speak_at=args.partner_speak_at,
        partner_rule=args.partner_rule,
        partner_news_z=args.partner_news_z,
        partner_conf_at=args.partner_conf_at,
        drives=not args.no_drives,
        sleep=args.sleep,
        sleep_floor=args.sleep_floor,
        let_go=args.let_go,
        flip=args.flip,
        ground=args.ground,
        look=args.look,
        lp_eps=args.lp_eps,
        leave=args.leave,
        flip_at=args.flip_at,
        prune=args.prune,
        harness_off=args.harness_off,
        region_lp=args.region_lp,
        memory=not args.no_memory,
        skill_price=args.skill_price,
        episodes_kept=args.episodes_kept,
        reader=args.reader,
        read=args.read,
        wall_ttl=args.wall_ttl,
        forget_failed=args.forget_failed,
    )
    if args.planner_off_after:
        print(
            json.dumps(
                grow_then_bare(cfg, args.planner_off_after, keep_planner=args.keep_planner),
                indent=1,
            )
        )
        return 0
    print(json.dumps(journey(cfg), indent=1))
    return 0


def _game_jepa_train(args: argparse.Namespace) -> int:
    from automat.game.jepa import JepaConfig, train

    cfg = JepaConfig(
        data=tuple(args.data),
        out=args.out,
        holdout_map=args.holdout_map,
        steps=args.steps,
        batch=args.batch,
        device=args.device,
        context=args.context,
        scale=args.scale,
    )
    report = train(cfg)
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=1))
    return 0


def _game_slam(args: argparse.Namespace) -> int:
    from automat.game.slam import SlamConfig, write

    cfg = SlamConfig(data=args.data, jepa=args.jepa, max_steps=args.max_steps)
    report = write(cfg, args.out)
    print(
        json.dumps(
            {k: (v["best_f1"] if isinstance(v, dict) else v) for k, v in report.items()}, indent=1
        )
    )
    return 0


def _game_reader_train(args: argparse.Namespace) -> int:
    from automat.game.reader import ReaderConfig, train

    cfg = ReaderConfig(
        data=tuple(args.data),
        val=tuple(args.val),
        jepa=args.jepa,
        out=args.out,
        ridge=args.ridge,
        device=args.device,
    )
    print(json.dumps(train(cfg), indent=1))
    return 0


def _game_bands(args: argparse.Namespace) -> int:
    """Surprise by timescale band for finished runs, from their swap_rows.npz."""
    import numpy as np

    from automat.game.bands import analyse

    table = {}
    for run in args.runs:
        d = np.load(Path(run) / "swap_rows.npz")
        streams = {k: d[k] for k in ("count", "jepa", "audio", "senses") if k in d.files}
        res = analyse(streams)
        (Path(run) / "bands.json").write_text(json.dumps(res, indent=1))
        c = res.get("count", {})
        table[run] = {
            "gates": res["gates"],
            "rho": c.get("gate_a_rho"),
            "asym": c.get("direction", {}).get("asymmetry"),
            "control": c.get("control_asymmetry"),
        }
    print(json.dumps(table, indent=1))
    return 0


def _game_latent_spectra(args: argparse.Namespace) -> int:
    """Each latent dimension as a string: slowness, spectra, SFA, read-outs (gates C1-C3)."""
    import numpy as np

    from automat.game.jepa import load_runs
    from automat.game.latent_spectra import SLOW, analyse, encode, figure, slowness

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(tuple(args.data))
    frames = np.concatenate([r["frames"] for r in runs])
    ram = np.concatenate([r["ram"] for r in runs])
    lengths = [len(r["frames"]) for r in runs]
    res: dict = {}
    counts = []
    for i, j in enumerate(args.jepa):
        z = encode(j, frames)
        counts.append(int((slowness(z, lengths) < SLOW).sum()))
        if i == 0:
            res = analyse(z, ram, lengths)
            figure(res, str(out / "latent_spectra.png"))
    res["slow_dims_by_jepa"] = dict(zip(args.jepa, counts, strict=True))
    if len(counts) > 1:
        res["gates"]["C3"] = all(b > a for a, b in zip(counts[:-1], counts[1:], strict=False))
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    (out / "latent_spectra.json").write_text(json.dumps({"latent_spectra": clean}, indent=1))
    print(json.dumps({k: clean[k] for k in clean if k != "slowness_sorted"}, indent=1))
    return 0


def _game_theory_tests(args: argparse.Namespace) -> int:
    """The core loop against the loudest sense, and what precedes discovery (gates fixed)."""
    from automat.game.theory_tests import run

    res = run(args.runs)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {"loop": {k: v for k, v in res["loop"].items() if k != "runs"}, "flip": res["flip"]},
            indent=1,
        )
    )
    return 0


def _game_attempts(args: argparse.Namespace) -> int:
    from automat.game.attempts import AttemptsConfig, run_attempts, splits_table
    from automat.game.journey import JourneyConfig

    jc = JourneyConfig(
        rom=args.rom,
        start_state=args.start_state,
        out=args.out,
        goal_map=args.goal_map,
        options=args.options,
        seed=args.seed,
        places=args.places,
        place_threshold=args.place_threshold,
        merge_places=not args.no_merge,
        blank_player=not args.keep_sprite,
    )
    milestones = tuple(int(m) for m in args.milestones.split(","))
    cfg = AttemptsConfig(jc, attempts=args.attempts, memory=not args.fresh, milestones=milestones)
    print(splits_table(run_attempts(cfg)))
    return 0


def _dialogue_run(args: argparse.Namespace) -> int:
    from automat.dialogue.loop import Setup
    from automat.dialogue.run import Plan, run_plan

    setup = Setup(
        opener=args.opener, memory=args.memory, system_a=args.system, system_b=args.system
    )
    plan = Plan(
        model_a=args.a,
        model_b=args.b,
        turns=args.turns,
        temperatures=args.temperature,
        flip_after=args.flip_after,
        seeds=args.seed,
        max_new_tokens=args.max_new_tokens,
        quantize=args.quantize,
        dtype=args.dtype,
        device=args.device,
        setup=setup,
    )
    print(run_plan(plan, Path(args.out)))
    return 0


def _dialogue_analyse(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from automat.dialogue.analysis import analyse

    path = Path(args.path)
    if path.is_dir():
        path = path / "turns.jsonl"
    turns = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    print(json.dumps(asdict(analyse(turns)), indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="automat")
    sub = parser.add_subparsers(dest="command", required=True)

    schema = sub.add_parser("schema", help="event schema").add_subparsers(dest="sub", required=True)
    exp = schema.add_parser("export", help="write the JSON Schema file")
    exp.add_argument("--out", default="schema/automat-events.v0.json")
    exp.set_defaults(func=_schema_export)

    bench = sub.add_parser("bench", help="benches").add_subparsers(dest="sub", required=True)
    sur = bench.add_parser("surprise", help="step 1: run surprise models over clips")
    sur.add_argument("--config", required=True)
    sur.set_defaults(func=_bench_surprise)

    seg = bench.add_parser("segmentation", help="step 1: score a run against human boundaries")
    seg.add_argument("run")
    seg.add_argument(
        "--human", nargs="+", required=True, help="reference files from prepare_stories"
    )
    seg.add_argument("--control", nargs="*", default=["pause", "loudness"])
    seg.set_defaults(func=_bench_segmentation)
    rec = bench.add_parser("recall", help="step 2: do a run's boundaries predict free recall?")
    rec.add_argument("run")
    rec.add_argument("--stories", required=True, help="derived/stories.jsonl")
    rec.add_argument("--recalls", required=True, help="derived/recalls.jsonl")
    rec.add_argument("--human", nargs="*", help="human boundary files to score alongside")
    rec.add_argument("--control", nargs="*", default=["pause", "loudness"])
    rec.add_argument(
        "--judge", action="store_true", help="score recall with a judge model, not embeddings"
    )
    rec.add_argument("--rebuild", action="store_true", help="re-match recalls to sentences")
    rec.set_defaults(func=_bench_recall)

    viz = sub.add_parser("viz", help="figures").add_subparsers(dest="sub", required=True)
    tl = viz.add_parser("timeline", help="timeline viewer for a run")
    tl.add_argument("run")
    tl.add_argument("--clip")
    tl.set_defaults(func=_viz_timeline)

    mem = sub.add_parser("memory", help="the memory-first track (run, evaluate, retrieve, forget)")
    mem.add_argument("rest", nargs=argparse.REMAINDER)
    mem.set_defaults(func=_memory)

    mix = sub.add_parser("mixer", help="many model APIs in one context mixer").add_subparsers(
        dest="sub", required=True
    )
    mr = mix.add_parser("run", help="ask, grade, mix, keep or drop; writes a run folder")
    mr.add_argument("--config", required=True)
    mr.set_defaults(func=_mixer_run)

    mk = sub.add_parser("markets", help="paper trading on prediction markets").add_subparsers(
        dest="sub", required=True
    )
    mf = mk.add_parser("fetch", help="cache resolved Manifold markets and their bets (free)")
    mf.add_argument("--data", default="data/markets/manifold")
    mf.add_argument("--since", default="2025-06-01")
    mf.add_argument("--min-bettors", type=int, default=15)
    mf.set_defaults(func=_markets_fetch)
    mb = mk.add_parser("backtest", help="walk-forward paper trading with the trust gate")
    mb.add_argument("--data", default="data/markets/manifold")
    mb.add_argument("--out", default="runs/markets")
    mb.add_argument("--frac", type=float, default=0.5, help="decide this far into each market")
    mb.add_argument("--edge", type=float, default=0.03)
    mb.add_argument("--train-share", type=float, default=0.6)
    mb.add_argument("--capacity", type=int, default=300)
    mb.add_argument("--explore", type=float, default=0.2)
    mb.set_defaults(func=_markets_backtest)
    game = sub.add_parser("game", help="Pokémon Red (step 8)").add_subparsers(
        dest="sub", required=True
    )
    grec = game.add_parser("record", help="play with a stand-in policy and record a run folder")
    grec.add_argument(
        "--rom",
        default="roms/pokemon_red.gb",
        help="a ROM dumped from your own cartridge (default: roms/pokemon_red.gb, git-ignored)",
    )
    grec.add_argument("--out", required=True)
    grec.add_argument("--steps", type=int, default=2000)
    grec.add_argument("--seed", type=int, default=0)
    grec.add_argument("--frame-every", type=int, default=0)
    grec.add_argument("--start-state", help="a PyBoy save state to begin from")
    grec.set_defaults(func=_game_record)
    grep_ = game.add_parser("repeat", help="stage 2: the same stretch again and again, three ways")
    grep_.add_argument("--rom", default="roms/pokemon_red.gb")
    grep_.add_argument("--start-state", default="roms/pokemon_red.gb.state")
    grep_.add_argument("--out", required=True)
    grep_.add_argument("--repeats", type=int, default=5)
    grep_.add_argument("--seeds", type=int, default=3)
    grep_.add_argument("--options", type=int, default=200)
    grep_.set_defaults(func=_game_repeat)
    gj = game.add_parser("journey", help="a long run toward a goal map (default Viridian City)")
    gj.add_argument("--rom", default="roms/pokemon_red.gb")
    gj.add_argument(
        "--start-state", default="roms/pokemon_red.gb.state", help='"" to start from power-on'
    )
    gj.add_argument("--out", required=True)
    gj.add_argument("--goal-map", type=int, default=1)
    gj.add_argument("--options", type=int, default=10000)
    gj.add_argument("--seed", type=int, default=0)
    gj.add_argument("--data", action="store_true", help="also write JEPA training data")
    gj.add_argument("--no-macros", action="store_true", help="battles in plain presses")
    gj.add_argument("--wall-ttl", type=int, default=0, help="recheck walls after N steps")
    gj.add_argument("--forget-failed", action="store_true", help="forget moves that keep failing")
    gj.add_argument("--places", default="", help="image jepa.pt: position from its latent map")
    gj.add_argument("--place-threshold", type=float, default=0.05)
    gj.add_argument("--no-merge", action="store_true", help="do not merge duplicate places")
    gj.add_argument("--keep-sprite", action="store_true", help="do not blank the player")
    gj.add_argument("--audio", action="store_true", help="hear the game: log audio surprise")
    gj.add_argument("--skill-price", type=float, default=1.0, help="price on skill upkeep")
    gj.add_argument("--episodes-kept", type=int, default=500, help="episodic store size")
    gj.add_argument("--no-memory", action="store_true", help="no episode recall and replay")
    gj.add_argument("--region-lp", action="store_true", help="fun per place pulls the frontier")
    gj.add_argument(
        "--story-signal", default="flags", choices=("flags", "surprise"),
        help="what tells errands the story moved on",
    )  # fmt: skip
    gj.add_argument("--raw-buttons", action="store_true", help="single presses only")
    gj.add_argument("--no-explore", action="store_true", help="no frontier planner")
    gj.add_argument("--no-drives", action="store_true", help="no faint risk or heal places")
    gj.add_argument("--sleep", action="store_true", help="sleep when surprise sits low")
    gj.add_argument("--sleep-floor", type=float, default=2.0, help="bits a step")
    gj.add_argument("--let-go", type=float, default=0.3, help="fade on waking")
    gj.add_argument("--lp-eps", type=float, default=0.05, help="stale: learning below")
    gj.add_argument("--leave", type=float, default=10.0, help="stale: dull the basin by")
    gj.add_argument("--look", type=int, default=0, help="repeats after a surprise")
    gj.add_argument("--ground", action="store_true", help="find body and walls from pixels")
    gj.add_argument(
        "--flip",
        default="",
        choices=["", "senses", "boredom", "stale", "retarget", "learned", "slow", "partner"],
        help="pressure",
    )
    gj.add_argument("--flip-at", type=float, default=300.0, help="pressure that gives way")
    gj.add_argument("--prune", type=float, default=0.3, help="share pruned at a flip")
    gj.add_argument("--harness-off", type=int, default=2000, help="bare steps after a flip")
    gj.add_argument("--partner", choices=["", "random", "minicpm"], default="", help="world model")
    gj.add_argument("--partner-every", type=int, default=50, help="options between its checks")
    gj.add_argument("--partner-speak-at", type=float, default=0.0, help="wish-to-talk bits")
    gj.add_argument("--partner-rule", choices=["wants", "surprise"], default="wants")
    gj.add_argument("--partner-news-z", type=float, default=3.0, help="its own news, in sd")
    gj.add_argument("--partner-conf-at", type=float, default=0.3, help="answer only if this sure")
    gj.add_argument("--slow-silent", action="store_true", help="flip slow: never answer a cry")
    gj.add_argument(
        "--keep-planner", action="store_true", help="with --planner-off-after: keep it on"
    )
    gj.add_argument(
        "--navigator", choices=["bfs", "td", "sr"], default="bfs", help="planner: bfs, td, or sr"
    )
    gj.add_argument(
        "--planner-off-after",
        type=int,
        default=0,
        help="grow for N options (out/phase1), then replay from the start, memory kept, no planner",
    )
    gj.add_argument("--battle-blind", action="store_true", help="no battle flag, no macros")
    gj.add_argument("--errands", action="store_true", help="relisten after story changes")
    gj.add_argument("--reader", default="", help="reader.npz: battle and HP off the screen")
    gj.add_argument("--read", default="battle,hp", help="facts the reader replaces")
    gj.add_argument(
        "--senses-cut",
        action="store_true",
        help="cut episodes at the JEPA's and audio's surprise, not at RAM map and battle flags",
    )
    gj.add_argument("--jepa-online", action="store_true", help="the JEPA keeps learning")
    gj.add_argument("--jepa", default="", help="jepa.pt to ride along (the swap test)")
    gj.set_defaults(func=_game_journey)
    gt = game.add_parser("jepa-train", help="stage 3: train a JEPA on journey data")
    gt.add_argument("--data", nargs="+", required=True, help="run folders with jepa/ data")
    gt.add_argument("--out", required=True)
    gt.add_argument("--holdout-map", type=int, default=39)
    gt.add_argument("--steps", type=int, default=20000)
    gt.add_argument("--batch", type=int, default=256)
    gt.add_argument("--device", default="auto")
    gt.add_argument("--context", type=int, default=1, help="frames per clip: 4 for video")
    gt.add_argument("--scale", type=int, default=2, help="2: 72x80 screens; 1: full 144x160")
    gt.set_defaults(func=_game_jepa_train)
    gr = game.add_parser("reader-train", help="read battle and HP bars off the screen")
    gr.add_argument("--data", nargs="+", required=True, help="run folders with jepa/ data")
    gr.add_argument("--val", nargs="*", default=[], help="held-out run folders")
    gr.add_argument("--jepa", default="", help="image jepa.pt; empty: pixels only")
    gr.add_argument("--out", required=True)
    gr.add_argument("--ridge", type=float, default=10.0)
    gr.add_argument("--device", default="auto")
    gr.set_defaults(func=_game_reader_train)
    gb = game.add_parser("bands", help="surprise by timescale band, from finished runs")
    gb.add_argument("runs", nargs="+", help="run folders with swap_rows.npz")
    gb.set_defaults(func=_game_bands)
    gl = game.add_parser("latent-spectra", help="each JEPA latent dimension as a string")
    gl.add_argument("--jepa", nargs="+", required=True, help="jepa.pt, in order of training data")
    gl.add_argument("--data", nargs="+", required=True, help="run folders with jepa/ chunks")
    gl.add_argument("--out", required=True)
    gl.set_defaults(func=_game_latent_spectra)
    gt2 = game.add_parser("theory-tests", help="core loop and what precedes discovery")
    gt2.add_argument("runs", nargs="+", help="run folders with swap_rows.npz")
    gt2.add_argument("--out", default="theory_tests.json")
    gt2.set_defaults(func=_game_theory_tests)
    gd = game.add_parser("deep", help="the deep end: pixels in, presses out, nothing handed over")
    gd.add_argument("--rom", default="roms/pokemon_red.gb")
    gd.add_argument("--out", required=True)
    gd.add_argument("--steps", type=int, default=100000)
    gd.add_argument("--seed", type=int, default=0)
    gd.add_argument("--goal-map", type=int, default=1)
    gd.add_argument("--partner", choices=["", "random", "minicpm"], default="")
    gd.add_argument("--partner-every", type=int, default=50)
    gd.add_argument("--partner-news-z", type=float, default=3.0)
    gd.add_argument("--partner-conf-at", type=float, default=0.2)
    gd.add_argument("--flip-at", type=int, default=300, help="flat steps before it cries")
    gd.add_argument("--news-z", type=float, default=3.0)
    gd.add_argument("--mode", choices=["talk", "drive"], default="talk", help="drive: it plays")
    gd.add_argument("--drive-every", type=int, default=4, help="drive: its presses, 1 in N")
    gd.add_argument(
        "--until",
        choices=["map", "gym"],
        default="map",
        help="gym: end only on a badge or the Hall of Fame (with --steps 0, no step cap)",
    )
    gd.add_argument(
        "--replay",
        choices=["plain", "surprise"],
        default="plain",
        help="surprise: keep and replay its own memory by how much it surprised",
    )
    gd.set_defaults(func=_game_deep)
    gf = game.add_parser(
        "first", help="prediction from first principles: exact symbols, Bayesian counts, info gain"
    )
    gf.add_argument("--rom", default="roms/pokemon_red.gb")
    gf.add_argument("--out", default="runs/first")
    gf.add_argument("--steps", type=int, default=0, help="0: no cap")
    gf.add_argument("--seed", type=int, default=0)
    gf.add_argument("--until", choices=["map", "gym"], default="gym")
    gf.add_argument("--goal-map", type=int, default=1)
    gf.add_argument("--horizon", type=int, default=2, help="lookahead in presses")
    gf.add_argument(
        "--partner",
        choices=["", "random", "minicpm"],
        default="",
        help="a world model on the GPU, in its own thread, talking through the channel",
    )
    gf.set_defaults(func=_game_first)
    gh = game.add_parser("hive", help="first, as one mind with many bodies: one per core")
    gh.add_argument("--rom", default="roms/pokemon_red.gb")
    gh.add_argument("--out", default="runs/hive")
    gh.add_argument("--bodies", type=int, default=8)
    gh.add_argument("--steps", type=int, default=0, help="per body; 0: no cap")
    gh.add_argument("--until", choices=["map", "gym"], default="gym")
    gh.add_argument("--horizon", type=int, default=2)
    gh.add_argument("--sync-every", type=int, default=2000)
    gh.add_argument("--memory-mb", type=int, default=0, help="per body; over it, prune harder")
    gh.add_argument("--prune-every", type=int, default=20000)
    gh.add_argument("--partner", choices=["", "random", "minicpm"], default="")
    gh.set_defaults(func=_game_hive)
    ga = game.add_parser("attempts", help="the same stretch again and again, with split times")
    ga.add_argument("--rom", default="roms/pokemon_red.gb")
    ga.add_argument("--start-state", default="roms/pokemon_red.gb.state")
    ga.add_argument("--out", required=True)
    ga.add_argument("--goal-map", type=int, default=1)
    ga.add_argument("--milestones", default="12,1", help="map ids in order (Route 1, Viridian)")
    ga.add_argument("--attempts", type=int, default=5)
    ga.add_argument("--options", type=int, default=20000, help="per attempt")
    ga.add_argument("--seed", type=int, default=0)
    ga.add_argument("--fresh", action="store_true", help="a new agent every attempt: no memory")
    ga.add_argument("--places", default="", help="image jepa.pt: position from its latent map")
    ga.add_argument("--place-threshold", type=float, default=0.05)
    ga.add_argument("--no-merge", action="store_true", help="do not merge duplicate places")
    ga.add_argument("--keep-sprite", action="store_true", help="do not blank the player")
    ga.set_defaults(func=_game_attempts)
    gs = game.add_parser("slam", help="map places from latents only, scored against the RAM")
    gs.add_argument("--data", required=True, help="a run folder with jepa/ data")
    gs.add_argument("--jepa", default="", help="jepa.pt; empty: pixel baseline only")
    gs.add_argument("--max-steps", type=int, default=10000)
    gs.add_argument("--out", required=True, help="report .json path")
    gs.set_defaults(func=_game_slam)
    dia = sub.add_parser("dialogue", help="two chat models talk; measure surprise to equilibrium")
    dsub = dia.add_subparsers(dest="sub", required=True)
    dr = dsub.add_parser("run", help="run conversations (needs the gpu extra)")
    dr.add_argument("--a", default="Qwen/Qwen3-1.7B", help="model that hears the opener")
    dr.add_argument("--b", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    dr.add_argument("--turns", type=int, default=60)
    dr.add_argument("--temperature", type=float, nargs="+", default=[0.7], help="0 is greedy")
    dr.add_argument(
        "--flip-after", type=int, nargs="+", default=[0], help="stale turns before a flip; 0 off"
    )
    dr.add_argument("--seed", type=int, nargs="+", default=[0])
    dr.add_argument("--max-new-tokens", type=int, default=96)
    dr.add_argument("--memory", type=int, default=16, help="messages each model keeps in view")
    dr.add_argument("--quantize", choices=["none", "8bit", "4bit"], default="none")
    dr.add_argument(
        "--opener",
        default="Hello! You're talking with another AI. Talk about whatever you like.",
    )
    dr.add_argument("--dtype", default="bfloat16", help="float16 on cards without bf16 (T4, P100)")
    dr.add_argument("--device", default="cuda", help="cuda, or cpu (slow, but leaves the GPU free)")
    dr.add_argument("--system", default=None, help="system prompt for both models")
    dr.add_argument("--out", default="runs/dialogue")
    dr.set_defaults(func=_dialogue_run)
    da = dsub.add_parser("analyse", help="name the equilibrium of a saved conversation")
    da.add_argument("path", help="a conversation folder or its turns.jsonl")
    da.set_defaults(func=_dialogue_analyse)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
