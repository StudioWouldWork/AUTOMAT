"""A long run from a save state toward a goal map, and the JEPA training data it leaves behind.

`journey` plays AUTOMAT (memory on) until it reaches the goal map or runs out of options. It logs
every game event, saves an emulator state the first time it enters each map (so later runs can
start there), and writes a summary. With `data=True` it also writes JEPA pretraining data, in
chunks under <out>/jepa/: grayscale frames (144 x 160, uint8), the action taken, and a compact
RAM vector per step (map, x, y, battle, party HP and levels, opponent HP).
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.agent import Agent, AgentConfig
from automat.game.bands import analyse as band_analyse
from automat.game.contingency import WALK, Contingency
from automat.game.contingency import score as crib_score
from automat.game.epiplexity import EpiplexityBook
from automat.game.events import diff
from automat.game.maps import map_name
from automat.game.options import run_option
from automat.game.record import IntroLatch
from automat.game.state import GameState

ACTIONS = ("a", "b", "start", "select", "up", "down", "left", "right", "wait")


@dataclass
class JourneyConfig:
    rom: str
    start_state: str  # "" starts from power-on: AUTOMAT plays the intro itself
    out: str
    goal_map: int = 1  # Viridian City
    options: int = 10000
    seed: int = 0
    data: bool = False
    chunk: int = 5000  # steps per data file
    places: str = ""  # an image jepa.pt: AUTOMAT's position comes from its own latent place map
    place_threshold: float = 0.05
    merge_places: bool = True  # with a place map: merge places the same moves lead out of
    reader: str = ""  # reader.npz: read battle and HP bars off the screen instead of RAM
    read: str = "battle,hp"  # which facts the reader replaces: battle, hp, text
    skill_price: float = 1.0  # price on a skill's upkeep
    episodes_kept: int = 500  # episodic store size
    memory: bool = True  # recall episodes on surprise and replay them
    region_lp: bool = False  # learning progress per place pulls the frontier (agent.py)
    raw_buttons: bool = False  # the deep end: single presses only
    explore: bool = True  # the frontier planner
    partner: str = ""  # a world model on the other end of the channel: random, minicpm
    partner_every: int = 50  # options between checks of the partner's own wish to talk
    partner_speak_at: float = 0.0  # its wish to talk (bits) above which it speaks unprompted
    # "wants": it speaks when its trained wish to talk is high, and whenever AUTOMAT cries.
    # "surprise": symmetric. Each side speaks from its own surprise. AUTOMAT cries (stuck) or
    # sends news (its surprise far above usual); the partner speaks on its own news (its KL
    # surprise z above `partner_news_z`). Either way the partner answers only if it is sure
    # (confidence at least `partner_conf_at`), else it passes: a gate on who knows this screen.
    partner_rule: str = "wants"
    partner_news_z: float = 3.0
    partner_conf_at: float = 0.3
    slow_silent: bool = False  # flip slow: the slow level never answers a cry (control)
    navigator: str = "bfs"  # how the planner heads out: bfs (written) or td (learned, agent.py)
    drives: bool = True  # faint risk and heal places
    sleep: bool = False  # sleep when surprise sits low (agent.py)
    sleep_floor: float = 2.0
    let_go: float = 0.3
    flip: str = ""
    look: int = 0
    lp_eps: float = 0.05
    leave: float = 10.0
    flip_at: float = 300.0
    prune: float = 0.3
    harness_off: int = 2000
    battle_blind: bool = False  # told nothing about battles: no flag, no opponent, no macros
    story_signal: str = "flags"  # flags (RAM) or surprise (noticed itself), for errands
    errands: bool = False  # after a story change, go back and listen again (agent.py)
    senses_cut: bool = False  # cut episodes at the JEPA's and the audio's surprise, not RAM
    audio: bool = False  # hear the game: log an audio surprise and spectral flux per step
    ground: bool = False  # self-contingency: find its body and walls from the screen alone
    blank_player: bool = True  # with a place map: blank the player sprite before encoding
    jepa_online: bool = False  # the riding JEPA keeps learning during the run
    jepa: str = ""  # a trained jepa.pt: ride along and log its surprise beside the count models'
    wall_ttl: int = 0
    forget_failed: bool = False
    macros: bool = True  # False: no fight/run button sequences, battles in plain presses


def ram_vector(s: GameState) -> list[int]:
    party = [0] * 18
    for i, m in enumerate(s.party[:6]):
        party[i * 3 : i * 3 + 3] = [m.species_id, m.level, m.hp]
    opp = s.opponent
    lead_max = s.party[0].max_hp if s.party else 0
    return [
        s.map_id,
        s.x,
        s.y,
        s.battle,
        *party,
        opp.hp if opp else 0,
        int(bool(s.text)),
        lead_max,  # 24 and 25: max HP, so the HP bars can be read as fractions (reader.py)
        opp.max_hp if opp else 0,
    ]


class DataWriter:
    def __init__(self, folder: Path, chunk: int):
        self.folder, self.chunk = folder, chunk
        folder.mkdir(parents=True, exist_ok=True)
        self.frames: list[np.ndarray] = []
        self.actions: list[int] = []
        self.ram: list[list[int]] = []
        self.n_files = 0
        self.n_steps = 0

    def add(self, frame: np.ndarray, action: str, s: GameState) -> None:
        self.frames.append(frame.mean(axis=2).astype(np.uint8))
        self.actions.append(ACTIONS.index(action))
        self.ram.append(ram_vector(s))
        self.n_steps += 1
        if len(self.frames) >= self.chunk:
            self.flush()

    def flush(self) -> None:
        if not self.frames:
            return
        np.savez_compressed(
            self.folder / f"chunk{self.n_files:04d}.npz",
            frames=np.stack(self.frames),
            actions=np.array(self.actions, dtype=np.uint8),
            ram=np.array(self.ram, dtype=np.int32),
        )
        self.n_files += 1
        self.frames, self.actions, self.ram = [], [], []


def aliasing(log: list[tuple[int, int, float]], agent: Agent) -> dict[str, Any]:
    """Surprise at look-alike places against places that look like no other. A place id that
    stands for more than one true tile is aliased: the screen alone cannot tell them apart, so
    part of its surprise is reducible by memory (GENERALISED.md, the floor moves). Compared over
    the second half of the run, after memory has had time to work."""
    truths: dict[int, set[int]] = {}
    for key, pid, _ in log:
        truths.setdefault(agent.canon((0, pid, 0))[1], set()).add(key)
    late = log[len(log) // 2 :]
    out: dict[str, Any] = {}
    for name, test in (("aliased", lambda n: n > 1), ("unique", lambda n: n == 1)):
        xs = [s for key, pid, s in late if test(len(truths[agent.canon((0, pid, 0))[1]]))]
        out[name] = {
            "steps": len(xs),
            "mean_surprise": round(float(np.mean(xs)), 4) if xs else None,
        }
    out["aliased_place_ids"] = sum(1 for v in truths.values() if len(v) > 1)
    out["place_ids"] = len(truths)
    return out


def cut_score(cuts: list[int], marks: list[int], late: int = 4) -> dict[str, Any]:
    """How well episode boundaries fall at true events. A cut counts as on an event when it
    falls at it or up to `late` steps after it (what is seen plays out over the next steps)."""
    m = np.array(sorted(marks))
    c = np.array(sorted(cuts))

    def near(x: np.ndarray, ys: np.ndarray, lo: int, hi: int) -> int:
        if not len(x) or not len(ys):
            return 0
        i = np.searchsorted(ys, x + lo)
        j = np.searchsorted(ys, x + hi, side="right")
        return int((j > i).sum())

    on = near(c, m, -late, 0)  # cuts with an event at most `late` steps before
    caught = near(m, c, 0, late)  # events with a cut at most `late` steps after
    return {
        "cuts": len(c),
        "events": len(m),
        "precision": round(on / len(c), 3) if len(c) else None,
        "recall": round(caught / len(m), 3) if len(m) else None,
    }


def new_agent(cfg: JourneyConfig, seed: int | None = None) -> Agent:
    return Agent(
        AgentConfig(
            memory=cfg.memory,
            skill_price=cfg.skill_price,
            episodes_kept=cfg.episodes_kept,
            macros=cfg.macros and not cfg.battle_blind,
            raw_buttons=cfg.raw_buttons,
            explore=cfg.explore,
            navigator=cfg.navigator,
            slow_silent=cfg.slow_silent,
            drives=cfg.drives,
            sleep=cfg.sleep,
            sleep_floor=cfg.sleep_floor,
            let_go=cfg.let_go,
            flip=cfg.flip,
            look=cfg.look,
            lp_eps=cfg.lp_eps,
            leave=cfg.leave,
            flip_at=cfg.flip_at,
            prune=cfg.prune,
            harness_off=cfg.harness_off,
            wall_ttl=cfg.wall_ttl,
            forget_failed=cfg.forget_failed,
            merge_places=cfg.merge_places,
            senses_cut=cfg.senses_cut,
            errands=cfg.errands,
            story_signal=cfg.story_signal,
            region_lp=cfg.region_lp,
        ),
        seed=cfg.seed if seed is None else seed,
    )


def journey(cfg: JourneyConfig, agent: Agent | None = None, places: Any = None) -> dict[str, Any]:
    """One run. Pass an `agent` (and a `places` map) from an earlier run to carry its memory
    over: its predictors, episodes, skills, own map, risks and heal places (see attempts.py).
    Steps in the summary count from this run's start."""
    from automat.game.emulator import Game

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "states").mkdir(exist_ok=True)
    game = Game(cfg.rom, fresh=not cfg.start_state, sound=cfg.audio)
    if cfg.start_state:
        game.load(Path(cfg.start_state).read_bytes())
    intro = IntroLatch()  # from power-on, the game counts as started once the player walks
    if agent is None:
        agent = new_agent(cfg)
    agent.new_run()
    step0 = agent.step
    writer = DataWriter(out / "jepa", cfg.chunk) if cfg.data else None

    scorer = None
    if cfg.jepa:
        from automat.game.swap import JepaScorer

        scorer = JepaScorer(cfg.jepa, online=cfg.jepa_online)
        scorer.reset(game.screen())
    last_jepa = [0.0]
    if places is None and cfg.places:
        from automat.game.places import LatentPlaces

        places = LatentPlaces(
            cfg.places, threshold=cfg.place_threshold, blank_player=cfg.blank_player
        )
    from automat.game.episodes import SlotZ

    sense_z = SlotZ()  # running z-score of each sense, for one combined surprise: the larger
    cuts: list[int] = []  # steps an episode started at
    marks: list[int] = []  # steps with a true event: a new map, a battle, a text box
    trues: list[GameState] = []  # the true states behind the views AUTOMAT got, in order
    crib = Contingency() if cfg.ground else None
    epi = EpiplexityBook()
    crib_walls: list[bool] = []
    crib_truth: list[bool] = []
    last_true: list[GameState | None] = [None]
    # The JEPA error and the jump of each press, in order. An option runs all its presses before
    # any is logged, so reading the live values while logging gave every press the last one's.
    sigs: list[tuple[float, float, float, float]] = []
    ears = None
    if cfg.audio:
        from automat.game.audio import AudioSurprise, features

        ears = AudioSurprise()
    place_log: list[tuple[int, int]] = []  # (true place key, its place id), to score its map
    alias_log: list[tuple[int, int, float]] = []  # per step: true place, its place id, surprise

    reader = None
    if cfg.reader:
        from automat.game.reader import ScreenReader

        reader = ScreenReader(cfg.reader)
    read = set(cfg.read.split(",")) if reader else set()
    belief: dict[str, float] = {}  # each mon's HP bar as last seen, by slot
    tally = {"steps": 0, "battle_agree": 0, "battle_steps": 0, "hp_err": 0.0, "hp_n": 0}

    def see(s: GameState, frame: np.ndarray) -> GameState:
        """Battle and HP as read off the screen. Outside a battle no bar is drawn, so the
        lead's HP is the last bar AUTOMAT saw (full until it has seen one)."""
        assert reader is not None
        r = reader.read(frame)
        battle = r.get("battle", 0.0) > 0.5 if "battle" in read else s.in_battle
        tally["steps"] += 1
        tally["battle_agree"] += int(battle == s.in_battle)
        if "battle" in read:
            s = replace(s, battle=1 if battle else 0, opponent=s.opponent if battle else None)
        if "text" in read and "text" in r:
            from automat.game.reader import text_token

            s = replace(s, text=text_token(frame) if r["text"] > 0.5 else "")
        if "hp" in read and s.party:
            lead = s.party[0]
            if battle and "hp" in r:
                belief[lead.slot] = r["hp"]
                if s.in_battle and lead.max_hp:
                    tally["battle_steps"] += 1
                    tally["hp_err"] += abs(r["hp"] - lead.hp / lead.max_hp)
                    tally["hp_n"] += 1
            if not battle and belief and all(v <= 0.0 for v in belief.values()):
                # Walking about with every bar it saw at zero can only follow a whiteout, and a
                # whiteout heals the party: believe them full again. Before this, the last bar
                # stayed at zero for the rest of the run (13,121 "faints", heal mode forever).
                belief.clear()
            party = tuple(replace(m, hp=round(belief.get(m.slot, 1.0) * m.max_hp)) for m in s.party)
            opp = s.opponent
            if battle and opp is not None and "opp" in r:
                opp = replace(opp, hp=round(r["opp"] * opp.max_hp))
            s = replace(s, party=party, opponent=opp)
        return s

    def view(s: GameState, frame: np.ndarray | None) -> GameState:
        """What AUTOMAT is told. With a place map: no map, no coordinates, only its own place
        id. With a reader: battle and HP as seen. Dialogue and the rest stay as they are."""
        if reader is not None and frame is not None and s.started:
            s = see(s, frame)
        fighting = s.in_battle  # as read, or from RAM: for scoring the map only when blind
        if cfg.battle_blind:  # no battle flag at all: a battle is just more screens
            s = replace(s, battle=0, opponent=None)
        if places is None or frame is None or not s.started:
            return s
        pid = agent.canon((0, places.view(frame, bool(s.text), s.in_battle), 0))[1]
        if not s.text and not fighting:
            place_log.append((s.map_id * 1_000_000 + s.x * 1000 + s.y, pid))
        return replace(s, map_id=0, x=pid, y=0)

    def act(button: str) -> GameState:
        s = intro(game.act(button))
        trues.append(s)
        frame = None
        if writer or scorer or places or reader or crib:
            frame = game.screen()
            if writer:
                writer.add(frame, button, s)
            if scorer:
                last_jepa[0] = scorer.step(button, frame)
        seen = view(s, frame)
        heard = flux = 0.0
        feats = features(game.audio, game.sample_rate) if ears is not None else None
        if ears is not None and feats is not None:
            heard = ears.hear(feats)
            flux = ears.flux
        p = last_true[0]
        last_true[0] = s
        if crib is not None and frame is not None:
            wall = crib.see(button, frame, float(feats[-1]) if feats is not None else 0.0)
            if p is not None and button in WALK and p.started and not p.text and not p.in_battle:
                crib_walls.append(wall)
                crib_truth.append((p.map_id, p.x, p.y) == (s.map_id, s.x, s.y))
        sigs.append((last_jepa[0], places.jump if places is not None else 0.0, heard, flux))
        return seen

    true_prev = intro(game.state())
    prev = view(true_prev, game.screen() if places or reader else None)
    started_at = 0 if prev.started else None
    first_seen: dict[int, int] = {true_prev.map_id: 0} if true_prev.started else {}
    rows: list[dict[str, Any]] = []  # per step: true RAM before and after, and each surprise
    events: list[dict[str, Any]] = []
    reached = None
    surprise: list[float] = []
    trace: list[dict[str, Any]] = []
    partner = channel = None
    screens: deque[np.ndarray] = deque(maxlen=4)
    if cfg.partner:
        from automat.game.partner import Channel, make_partner

        partner, channel = make_partner(cfg.partner, cfg.seed), Channel(cfg.seed)
        screens.append(game.screen())
    p_z = SlotZ()  # the partner's own surprise against its usual
    looks: list[dict[str, Any]] = []  # every look: both sides' surprise, spoken or not
    p_secs = 0.0
    for i in range(cfg.options):
        if partner is not None and channel is not None and cfg.partner_rule == "surprise":
            if agent.crying or agent.news or i % cfg.partner_every == 0:
                look = partner.look(list(screens))
                p_secs += look.seconds
                z = 0.0
                if look.kl is not None:
                    z = p_z.z("kl", look.kl)
                its_news = z > cfg.partner_news_z
                why = "cry" if agent.crying else "news" if agent.news else "its_news"
                info = {
                    "why": why,
                    "partner_kl": None if look.kl is None else round(look.kl, 4),
                    "partner_kl_z": round(z, 2),
                    "partner_conf": round(look.confidence, 3),
                    "partner_wants": round(look.wants, 3),
                }
                looks.append(
                    {
                        "step": agent.step - step0,
                        **info,
                        "automat_bits": round(float(agent._all_surprise[-1]), 3)
                        if agent._all_surprise
                        else None,
                        "automat_fun": round(agent._fun_smooth, 4),
                    }
                )
                asked = agent.crying or agent.news
                if look.confidence >= cfg.partner_conf_at and (asked or its_news):
                    t0 = time.time()
                    said = partner.answer(list(screens), cry=agent.crying, look=look)
                    p_secs += time.time() - t0
                    agent.hear(
                        channel.symbol[said.word],
                        {"word": said.word, **info, **said.extra},
                        confidence=look.confidence,
                    )
                elif asked:
                    agent.no_answer(info)
        elif partner is not None and channel is not None:
            wants = None
            if not agent.crying and i % cfg.partner_every == 0:
                wants = partner.wants_to_talk(list(screens))
            if agent.crying or (wants is not None and wants > cfg.partner_speak_at):
                said = partner.answer(list(screens), cry=agent.crying)
                agent.hear(
                    channel.symbol[said.word],
                    {
                        "word": said.word,  # for us: AUTOMAT hears only the symbol
                        "asked": agent.crying,
                        "partner_entropy": round(said.entropy, 3),
                        "partner_wants": round(said.wants if wants is None else wants, 3),
                        **said.extra,
                    },
                )
        option = agent.choose(prev)
        agent.skills.observe(option, agent.step)
        if i % 250 == 0:  # where it is and why it chose what it did, to read loops after a run
            lead = prev.party[0] if prev.party else None
            trace.append(
                {
                    "option": i,
                    "step": agent.step - step0,
                    "place": [true_prev.map_id, true_prev.x, true_prev.y],
                    "seen_as": [prev.map_id, prev.x, prev.y],
                    "hp": [lead.hp, lead.max_hp] if lead else None,
                    "text": prev.text[:40],
                    "battle": prev.battle,
                    "mode": agent.mode,
                    "chose": option,
                    "frontiers": agent.n_frontiers,
                    "target": list(agent._target) if agent._target else None,
                }
            )
        trues.clear()
        sigs.clear()
        steps = run_option(option, prev, act)
        for (action, cur), true_cur, (jepa_v, jump_v, audio_v, flux_v) in zip(
            steps, list(trues), list(sigs), strict=True
        ):
            senses = {}
            if scorer:
                senses["jepa"] = jepa_v
            if ears is not None:
                senses["audio"] = audio_v
            if places is not None:
                agent.jump = jump_v  # its own sense of a whole-screen change, for its rooms
            rec = agent.feel(prev, action, cur, option, senses or None)
            epi.add("count", sum(rec.surprise.values()), true_cur.map_id)
            if scorer:
                epi.add("jepa", jepa_v, true_cur.map_id)
            if ears is not None:
                epi.add("audio", audio_v, true_cur.map_id)
            zs = [sense_z.z(k, v) for k, v in senses.items()]
            if agent.store.cur is not None and agent.store.cur.start == agent.step:
                cuts.append(agent.step - step0)
            if (
                true_prev.map_id != true_cur.map_id
                or (not true_prev.in_battle and true_cur.in_battle)
                or (not true_prev.text and bool(true_cur.text))
            ):
                marks.append(agent.step - step0)
            step = rec.step - step0
            surprise.append(sum(rec.surprise.values()))
            if places is not None and cur.started and not cur.text and not cur.in_battle:
                key = true_cur.map_id * 1_000_000 + true_cur.x * 1000 + true_cur.y
                alias_log.append((key, cur.x, surprise[-1]))
            if prev.started and cur.started:
                rows.append(
                    {
                        "ram_prev": ram_vector(true_prev),
                        "ram_cur": ram_vector(true_cur),
                        "count": surprise[-1],
                        "place": rec.surprise.get("map", 0.0),  # where it expected to end up
                        "jepa": jepa_v,
                        "jump": jump_v,
                        "audio": audio_v,
                        "flux": flux_v,
                        "senses": max(zs) if zs else 0.0,
                    }
                )
            # Logged events come from the true states: with a place map AUTOMAT has no map ids,
            # so its own view never shows a map change or a whiteout.
            kinds = [c.kind for c in diff(true_prev, true_cur)] if places else rec.changes
            if places and "stuck" in rec.changes:
                kinds.append("stuck")
            for kind in kinds:
                events.append({"option": i, "step": step, "kind": kind, "map": true_cur.map_id})
            if started_at is None and true_cur.started:
                started_at = step
                (out / "states" / "started.state").write_bytes(game.save())
            if true_cur.started and true_cur.map_id not in first_seen:
                first_seen[true_cur.map_id] = step
                (out / "states" / f"map{true_cur.map_id:03d}.state").write_bytes(game.save())
            prev, true_prev = cur, true_cur
        if partner is not None:
            screens.append(game.screen())
        if true_prev.started and true_prev.map_id == cfg.goal_map:
            reached = agent.step - step0
            break
    if writer:
        writer.flush()
    game.close()
    if looks:
        with (out / "partner_looks.jsonl").open("w") as f:
            for row in looks:
                f.write(json.dumps(row) + "\n")
    if agent.msg_log:  # every message between the levels, for reading afterwards
        with (out / "messages.jsonl").open("w") as f:
            for m in agent.msg_log[agent._logged :]:
                f.write(json.dumps(m) + "\n")
        agent._logged = len(agent.msg_log)
    summary = {
        "partner_compute": {"looks": len(looks), "seconds": round(p_secs, 1)},
        "reached_goal_at_step": reached,
        "intro_done_at_step": started_at,
        "steps": agent.step - step0,
        "first_entry": {str(m): step for m, step in first_seen.items()},
        "maps": {map_name(m): step for m, step in sorted(first_seen.items(), key=lambda kv: kv[1])},
        "event_counts": _counts(events),
        "party": [(m.name, m.level, m.hp, m.max_hp) for m in true_prev.party],
        "badges": true_prev.badge_names,
        "jepa_steps": writer.n_steps if writer else 0,
        "surprise_by_2000_steps": _blocks(surprise, 2000),
        **agent.summary(),
    }
    if places is not None and place_log:
        from automat.game.slam import SlamConfig, score

        truth = np.array([t for t, _ in place_log])
        ids = np.array([agent.canon((0, p, 0))[1] for _, p in place_log])  # after all merges
        summary["place_map"] = {
            "places": places.n,
            "closures": places.closures,
            "merges": agent.merges,
            **score(ids, truth, SlamConfig(data="", pairs=100000, routes=200)),
        }
    if alias_log:
        summary["aliasing"] = aliasing(alias_log, agent)
    if ears is not None:
        summary["audio"] = {"sounds": ears.n, "rate": game.sample_rate}
    if crib is not None:
        summary["ground"] = crib.summary() | {"walls": crib_score(crib_walls, crib_truth)}
    from automat.game.swap import analyse

    signals = (
        ("count", "place")
        + (("jump",) if places is not None else ())
        + (("jepa",) if scorer else ())
        + (("audio", "flux") if ears is not None else ())
        + (("senses",) if scorer or ears is not None else ())
    )
    summary["epiplexity"] = epi.result()
    if rows:
        summary["bands"] = band_analyse(
            {k: np.array([r[k] for r in rows]) for k in ("count", "jepa", "audio", "senses")}
        )
    summary["episode_cuts"] = cut_score(cuts, marks)
    if reader is not None:
        summary["reader"] = {
            "read": sorted(read),
            "battle_agreement": round(tally["battle_agree"] / max(tally["steps"], 1), 4),
            "hp_bar_error_in_battle": round(tally["hp_err"] / max(tally["hp_n"], 1), 4),
        }
    train_maps = scorer.train_maps if scorer else set()
    summary["swap"] = analyse(rows, train_maps, signals)
    if scorer:
        summary["swap"]["jepa_train_maps"] = sorted(scorer.train_maps)
        summary["swap"]["jepa_online_updates"] = scorer.updates
    if rows:
        np.savez_compressed(
            out / "swap_rows.npz",
            ram_prev=np.array([r["ram_prev"] for r in rows]),
            ram_cur=np.array([r["ram_cur"] for r in rows]),
            count=np.array([r["count"] for r in rows]),
            place=np.array([r["place"] for r in rows]),
            jepa=np.array([r["jepa"] for r in rows]),
            jump=np.array([r["jump"] for r in rows]),
            audio=np.array([r["audio"] for r in rows]),
            flux=np.array([r["flux"] for r in rows]),
            senses=np.array([r["senses"] for r in rows]),
        )
    (out / "events.json").write_text(json.dumps(events))
    (out / "trace.json").write_text(json.dumps(trace))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    return summary


def _counts(events: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in events:
        out[e["kind"]] = out.get(e["kind"], 0) + 1
    return out


def _blocks(xs: list[float], size: int) -> list[float]:
    """Mean surprise, in bits per step, over each block of `size` steps."""
    return [round(float(np.mean(xs[i : i + size])), 2) for i in range(0, len(xs), size)]


def grow_then_bare(cfg: JourneyConfig, grow: int, keep_planner: bool = False) -> dict[str, Any]:
    """Grow a crystal, then take the help away. Phase 1 plays `grow` options as configured
    (with or without the planner) into out/phase1. Phase 2 starts again from the same start,
    the same agent keeping everything it learned (map, walls, skills, flip values), with the
    planner off, for `cfg.options` options into out/phase2. Does what grew under the planner
    carry over once it is gone, or did leaning on it leave less behind? A fresh agent with no
    planner is the control: phase 1 of a run that never had one."""
    from dataclasses import replace

    agent = new_agent(cfg)
    places = None
    if cfg.places:
        from automat.game.places import LatentPlaces

        places = LatentPlaces(
            cfg.places, threshold=cfg.place_threshold, blank_player=cfg.blank_player
        )
    root = Path(cfg.out)
    one = journey(replace(cfg, options=grow, out=str(root / "phase1")), agent=agent, places=places)
    if not keep_planner:  # keep_planner: the arm where its steering carries on into phase 2
        agent.cfg.explore = False
        agent._led = False
    two = journey(
        replace(cfg, explore=cfg.explore and keep_planner, out=str(root / "phase2")),
        agent=agent,
        places=places,
    )
    keep = ("reached_goal_at_step", "steps", "maps", "first_entry", "tiles_known")
    report = {
        "grow": grow,
        "keep_planner": keep_planner,
        "phase1": {k: one.get(k) for k in keep},
        "phase2": {k: two.get(k) for k in keep},
    }
    (root / "grow_then_bare.json").write_text(json.dumps(report, indent=1))
    return report
