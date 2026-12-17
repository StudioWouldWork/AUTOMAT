"""Stage 2 agent: the core online learning loop on RAM and text only.

Each option: AUTOMAT picks by curiosity (how unsure it is what the option will do here), the
harness runs it, every step's per-slot surprise is felt and learned from, learning progress is
tracked, episodes are cut at surprise, party sheets are updated, and skills nucleate. With memory
on, a surprise peak recalls episodes from the same place and replays them into the predictors.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from automat.game.drives import Drives, hp_band
from automat.game.episodes import EpisodeStore
from automat.game.events import Change, StuckWatch, diff
from automat.game.options import BATTLE_ONLY, OPTIONS, RAW, available, first_action, run_option
from automat.game.predict import SlotPredictors, transitions
from automat.game.progress import ProgressMeter
from automat.game.sheets import PartySheets
from automat.game.skills import SkillBook
from automat.game.state import GameState

Act = Callable[[str], GameState]
Place = tuple[int, int, int]


@dataclass
class AgentConfig:
    memory: bool = True  # recall episodes on surprise and replay them
    decay: float = 0.999  # per-step forgetting of the predictors' counts
    temperature: float = 0.5  # softmax over expected surprise when choosing
    explore: bool = True  # head for the nearest place with an untried direction (the frontier)
    # How it heads there. "bfs": breadth-first search over its map to the nearest frontier
    # (hand-written). "td": a value per place, learned from its own steps and from replay over
    # its own map (Dyna): reward is novelty (1/sqrt(1+visits)), unseen exits start at the
    # optimistic maximum 1/(1-gamma), and it steps to the neighbour worth most. Heading for the
    # nearest unknown is then learned, not written: the discount makes near unknowns worth more.
    navigator: str = "bfs"
    # "sr": no route search at all. It learns a successor map by TD from its own moves (and
    # replay): for each place, the discounted count of the places its moves tend to lead to,
    # M(s) <- M(s) + lr * (1_s + gamma * M(s') - M(s)), kept to its `sr_keep` largest entries.
    # To reach a target it takes the move whose remembered next place leads there most.
    sr_keep: int = 64
    sr_replay: int = 1000
    td_gamma: float = 0.95
    td_lr: float = 0.3
    replay_every: int = 250
    replay_n: int = 4000
    epsilon: float = 0.2  # share of choices left to curiosity alone while exploring
    map_cost: float = 15.0  # frontier cost per log visit to its map: worn-out maps cost more
    progress_pull: float = 40.0  # frontier pull per bit of learning progress on its map
    # Steps after which a wall counts as untried again; 0, never. The recheck (5000) cost Viridian
    # in a 9-run bisect: thousands of stale walls in the houses kept outbidding Route 1.
    wall_ttl: int = 0
    forget_failed: bool = False  # forget a known move after three blocked presses in a row
    merge_places: bool = False  # merge places that the same presses lead out of the same way
    # Cut episodes at what it sees and hears (the JEPA's error, the audio surprise) instead of
    # at the count models' surprise and RAM's map and battle flags.
    senses_cut: bool = False
    # Errands: when the story moves on, people may say something new and someone who stood in
    # the way may have moved. So it presses A at a wall the first time one blocks it (people and
    # signs answer), remembers where it was answered, and after each story change goes back to
    # those places to listen again, retrying the walls in front of them.
    errands: bool = False
    # What tells it the story moved on: "flags", the count of story flags in RAM; "surprise",
    # something it notices itself: someone it has heard before now says something else, or
    # words it has never seen come up without it pressing A (someone called out to it).
    story_signal: str = "flags"
    revisit_budget: int = 1500  # options spent revisiting per story change before giving up
    # Fun region by region (GENERALISED.md, section 11): learning progress per place on its
    # own map, summed over a place and its neighbours, pulls the frontier, and wear is counted
    # per region too. Measured as the drop in one running signal (per map, and with a latent
    # map there is one map), fun pays for walking somewhere quiet: the dark room.
    region_lp: bool = False
    skill_price: float = 1.0  # price on a skill's upkeep (sweep it for the Pareto front)
    episodes_kept: int = 500  # the episodic store's size: memory's cost
    region_window: int = 8
    raw_buttons: bool = False  # the deep end: single presses only, no walk or battle options
    # Sleep as a phase of the policy: when surprise has sat under `sleep_floor` bits a step for
    # a while (the dark room), stop and sleep: replay the most surprising episodes into the
    # predictors (consolidate), then let go: visits and the predictors fade by `let_go`, so
    # what it knows stays but nothing feels worn out, and it wakes curious again.
    sleep: bool = False
    sleep_floor: float = 2.0
    sleep_gap: int = 5000  # steps awake at least between sleeps
    # The flip: pressure builds until it gives way, like grains on a sandpile. "senses": only
    # picture and sound surprise above the ordinary (z > 1) adds grains, so a still room adds
    # none and it stays. "boredom": every step under `sleep_floor` bits adds grains. At the
    # flip it replays, then prunes the weakest `prune` of what it built (NIRVANA style: the
    # least used walls and skills go, so nothing it builds is permanent). "boredom" also drops
    # the harness (planner, walk options, macros) for `harness_off` steps.
    flip: str = ""
    # "stale" is the flip the Lean laws prove things about (AutomatGeneral, section 16): pressure
    # counts consecutive steps whose learning progress (surprise over the last `lp_half` steps
    # against the `lp_half` before) is at most `lp_eps`; any learning step resets it. At `flip_at`
    # steps it leaves: the places of the stale stretch become dull (visits x `leave`), the target
    # drops. Pruning stays a separate switch (`prune`, 0 for leave only).
    lp_eps: float = 0.05
    # "retarget" follows the theory spec (GENERALISED.md, what the flip should be): never delete
    # structure; pressure counts steps whose smoothed regional fun (over `fun_window` steps) is at
    # most `lp_eps`; at `flip_at` it fires only if some frontier's gap g (its surprise above its
    # floor; an unseen place's gap is the prior) pays more than staying: g * (1 - c^K) > K * f,
    # f the smoothed fun here now (at most eps), c = `learn_c`, K = `horizon`. Then that
    # frontier becomes the target.
    # "slow" adds a slower level above the fast one (hierarchical): it knows rooms, not tiles.
    # A room is its own: a run of places between whole-screen jumps (a door's fade), never the
    # game's map id. It sends one message down, a room to head for, and only when the fast level
    # is stuck (the retarget pressure: smoothed fun at most `lp_eps` for `flip_at` steps), so the
    # fast level is never told while it is still learning. What the fast level then learns over
    # the next `fun_window` steps comes back up as that room's worth. Rooms are weighed by worth
    # (each tried once, then mean plus a bonus for the less tried) discounted by room hops.
    fun_window: int = 200
    room_jump_z: float = 3.0  # a jump this many sd above usual starts or enters another room
    slow_gamma: float = 0.8
    # "partner": the channel to a world model (partner.py). Pressure as in "retarget"; at
    # `flip_at` it cries (sets `crying`, which the caller answers). A heard symbol is a bare id:
    # for `listen_window` steps after it, it picks presses by what each press has paid after
    # that symbol before (novelty and fun, mean plus a bonus for the less tried), so what the
    # symbol means is learned from what follows, or not at all.
    listen_window: int = 50
    stuck_frac: float = 0.5  # flip partner: fun below this share of its long-run level is flat
    stuck_long: int = 5000  # steps the long-run level of fun averages over
    news_z: float = 3.0  # its own surprise this far above its usual: it says "look here"
    news_gap: int = 200  # steps between two news messages at most
    slow_silent: bool = False  # the control: the slow level learns, hears cries, never answers
    leave_pick: str = "least_visited"  # "gap": the frontier with the most left to learn
    led_patience: int = 8  # leads in a row that go nowhere before a led move is dropped
    decide_every: int = 250  # "learned": how often it weighs staying against leaving
    learn_c: float = 0.95
    horizon: int = 50
    lp_half: int = 250
    leave: float = 10.0
    # A strange loop (GEB): it predicts its own surprise at each place and action. When a step
    # surprises it far more than it expected to be surprised, it looks longer: it tries the
    # same action again, up to `look` times, like an infant staring at a violated expectation.
    look: int = 0
    look_margin: float = 3.0  # bits above its own expected surprise that count as a violation
    flip_at: float = 300.0
    prune: float = 0.3
    harness_off: int = 2000
    let_go: float = 0.3  # visits per half-window for a place's learning progress
    macros: bool = True  # fight and run as button sequences; False leaves battles to plain presses
    drives: bool = True  # prefer not to faint: learned risks and heal places (see drives.py)
    risk_weight: float = (
        6.0  # bits of score per unit learned chance that an option ends in fainting
    )
    danger_cost: float = 60.0  # frontier cost, in tiles, per unit learned danger of its map now
    novelty: float = 2.0  # pull toward rarely visited places: novelty / sqrt(1 + visits)
    recall_z: float = 2.5
    recall_weight: float = 1.0
    lp_window: int = 30


@dataclass
class StepRecord:
    step: int
    option: str
    action: str
    map_id: int
    tile: tuple[int, int]
    surprise: dict[str, float]
    progress: dict[str, float]
    changes: list[str]
    recalled: list[str] = field(default_factory=list)


class Agent:
    def __init__(self, cfg: AgentConfig | None = None, seed: int = 0):
        self.cfg = cfg or AgentConfig()
        self.rng = np.random.default_rng(seed)
        self.pred = SlotPredictors()
        self.store = EpisodeStore(z_cut=self.cfg.recall_z, max_kept=self.cfg.episodes_kept)
        # plus the four planner steps
        self.skills = SkillBook(vocab=len(OPTIONS) + 4, price=self.cfg.skill_price)
        self.meter = ProgressMeter(window=self.cfg.lp_window)
        self.sheets = PartySheets()
        self.stuck = StuckWatch()
        self.step = 0
        self._since_decay = 0
        self.visits: dict[tuple[int, int, int], float] = {}
        # What each walk press did from each place: AUTOMAT's own learned map, used to plan.
        self.edges: dict[tuple[tuple[int, int, int], str], tuple[int, int, int]] = {}
        self.map_visits: dict[int, float] = {}
        self.map_surprise: dict[int, deque[float]] = {}
        self.place_surprise: dict[Place, deque[float]] = {}  # per place: surprise on each visit
        self.place_first: dict[Place, float] = {}  # its first visit's surprise
        self._all_surprise: deque[float] = deque(maxlen=1000)
        self._first_surprise: list[float] = []  # the run's first 1000 steps
        self._target: tuple[int, int, int] | None = None
        self.drives = Drives()
        self._heal_tries: dict[tuple[int, int, int], int] = {}
        self._pending: tuple[tuple[int, int, int], str] | None = None
        self._blocked: dict[tuple[tuple[int, int, int], str], int] = {}
        self._fails: dict[tuple[tuple[int, int, int], str], int] = {}
        self._since_pending: list[tuple[tuple[int, int, int], str]] = []
        self._wall_at: dict[tuple[tuple[int, int, int], str], int] = {}
        self.alias: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        self._incoming: dict[tuple[tuple[int, int, int], str], set[tuple[int, int, int]]] = {}
        self.merges = 0
        self.epoch = 0  # story changes seen
        self.talks: dict[Place, str] = {}  # where someone or something answered A, and facing
        self._talked: dict[Place, int] = {}  # the epoch it last listened there
        self._talk_tries: dict[Place, int] = {}
        self._poke: str | None = None  # a wall just learned: press A at it once
        self._revisit_spent = 0
        self.revisits = 0
        self.sleeps: list[int] = []  # steps it fell asleep at
        self.flips: list[int] = []  # steps the pressure gave way at
        self.meta: dict[tuple[Place, str], float] = {}  # its own expected surprise
        self.meta_err: deque[float] = deque(maxlen=2000)
        self.meta_err_by_2000: list[float] = []
        self._look_left = 0
        self._look_at: str | None = None
        self.looks = 0
        self.pressure = 0.0
        self._fun_now = 0.0
        self._fun_smooth = 1.0
        self._here: Place | None = None
        self.held = 0
        self.held_no_frontier = 0
        self.held_no_gap = 0
        self.flip_gaps: list[float] = []
        self._fun_peak = 0.0
        self._led = False
        self.V: dict[Place, float] = {}
        self.jump: float | None = None  # the screen's jump on the last press, set by the caller
        self.room_of: dict[Place, int] = {}
        self._room = 0
        self.room_links: dict[int, set[int]] = {}
        self.room_q: dict[int, float] = {}
        self.room_n: dict[int, int] = {}
        self.messages: list[int] = []  # steps the slow level spoke
        self.M: dict[Place, dict[Place, float]] = {}  # the successor map, learned
        # Every message between the levels, in order (capped), and each level's own surprise:
        # the fast level's is its count models'; the slow level's is how badly it predicted the
        # next room (bits) and how far its successor map was off (TD error size).
        self.msg_log: list[dict[str, object]] = []
        self.msg_counts: dict[str, int] = {}
        self.slow_bits: list[tuple[int, float]] = []
        self.sr_err: deque[float] = deque(maxlen=2000)
        self.sr_err_by_2000: list[float] = []
        self.room_trans: dict[int, dict[int, int]] = {}
        self._rooms: set[int] = set()
        self._logged = 0  # messages already written out by an earlier run
        self.crying = False
        self.news = False
        self._fun_long = 0.0
        self._news_at = -(10**9)
        self.heard: int | None = None
        self._heard_left = 0
        self._heard_act: str | None = None
        self.sym_q: dict[tuple[int, str], float] = {}
        self.sym_n: dict[tuple[int, str], int] = {}
        self.heard_followed = 0
        self._msg_room: int | None = None
        self._msg_left = 0
        self._msg_reward = 0.0
        self._led_still = 0
        self._led_at: Place | None = None
        self.led_giveups = 0
        self._since_rise = 0
        self._reward = 0.0
        self._last_choice: tuple[tuple[int, int], str] | None = None
        self._q: dict[tuple[tuple[int, int], str], float] = {}
        self._q_n: dict[tuple[tuple[int, int], str], int] = {}
        self._lp_bits: deque[float] = deque(maxlen=2 * self.cfg.lp_half)
        self._recent_places: deque[Place] = deque(
            maxlen=int(self.cfg.flip_at) if self.cfg.flip else 1
        )
        self._sense_stats: dict[str, tuple[float, float, int]] = {}
        self._bare_until = 0  # harness off until this step (the boredom flip)
        self._woke = 0
        self._heard: dict[Place, str] = {}  # what it last heard at each talk place
        self._texts: set[str] = set()  # every text it has seen open
        self._last_change = -(10**9)
        self._heal_spent = 0  # options spent heading to heal since it last healed
        self._heal_rest = 0  # options left before it tries healing again, after giving up
        self.mode = ""  # how the last option was chosen: heal, frontier or curious
        self.n_frontiers = 0

    def new_run(self) -> None:
        """A new attempt from the start: keep everything learned, drop what was in flight."""
        self._target = None
        self._pending = None
        self._since_pending = []
        self._heal_spent = self._heal_rest = 0
        self.drives.reset_battle()

    def map_progress(self, map_id: int) -> float:
        """Learning progress on a map: how much its surprise has fallen lately (bits per step)."""
        q = self.map_surprise.get(map_id)
        if not q or len(q) < q.maxlen:  # type: ignore[operator]
            return 0.0
        xs = list(q)
        half = len(xs) // 2
        return float(np.mean(xs[:half]) - np.mean(xs[half:]))

    def sleep_now(self) -> None:
        """Consolidate, then let go (see AgentConfig.sleep)."""
        self.sleeps.append(self.step)
        for ep in sorted(self.store.kept, key=lambda e: e.surprise, reverse=True)[:50]:
            for t in ep.transitions:
                self.pred.learn(t, self.cfg.recall_weight)
        self.forget(self.cfg.let_go)
        for m in list(self.map_visits):
            self.map_visits[m] *= self.cfg.let_go
        self.place_surprise.clear()
        self._target = None
        self._all_surprise.clear()
        self._woke = self.step

    def _sense_z(self, key: str, v: float) -> float:
        m, var, n = self._sense_stats.get(key, (v, 1.0, 0))
        z = (v - m) / np.sqrt(var + 1e-9) if n > 20 else 0.0
        a = 1.0 / min(n + 1, 2000)
        m2 = m + a * (v - m)
        self._sense_stats[key] = (m2, var + a * ((v - m) * (v - m2) - var), n + 1)
        return float(z)

    def _build_pressure(self, bits: float, senses: dict[str, float] | None) -> None:
        if self.cfg.flip == "senses":
            zs = [self._sense_z(k, v) for k, v in (senses or {}).items()]
            self.pressure += max(0.0, max(zs, default=0.0) - 1.0)
        elif self.cfg.flip == "boredom":
            self.pressure += max(0.0, self.cfg.sleep_floor - bits)
        elif self.cfg.flip == "learned":
            a = 1.0 / self.cfg.fun_window
            self._fun_smooth += a * (self._fun_now - self._fun_smooth)
            self._learned_flip()
            return
        elif self.cfg.flip == "partner":
            a = 1.0 / self.cfg.fun_window
            self._fun_smooth += a * (self._fun_now - self._fun_smooth)
            # Stuck against its own usual, not a fixed floor: with a fixed eps it never cried
            # in 100k steps (talk1). Flat is fun under `stuck_frac` of its long-run level.
            self._fun_long += (self._fun_smooth - self._fun_long) / self.cfg.stuck_long
            flat = self._fun_smooth <= max(self.cfg.lp_eps, 0.0) or (
                self._fun_smooth < self.cfg.stuck_frac * self._fun_long
            )
            self.pressure = self.pressure + 1.0 if flat else 0.0
            if self.pressure >= self.cfg.flip_at:  # unanswered, it cries again when still flat
                self.pressure = 0.0
                self.crying = True
                self.flips.append(self.step)
                self._say(
                    "up",
                    "cry",
                    {
                        "place": list(self._here) if self._here else None,
                        "fun": round(self._fun_smooth, 4),
                    },
                    float(self._all_surprise[-1]) if self._all_surprise else 0.0,
                )
            return
        elif self.cfg.flip == "slow":
            a = 1.0 / self.cfg.fun_window
            self._fun_smooth += a * (self._fun_now - self._fun_smooth)
            if self._msg_room is not None:
                self._msg_reward += self._fun_now
                self._msg_left -= 1
                if self._msg_left <= 0:
                    r = self._msg_room
                    n = self.room_n.get(r, 0) + 1
                    q = self.room_q.get(r, 0.0)
                    self.room_q[r] = q + (self._msg_reward - q) / n
                    self.room_n[r] = n
                    self._msg_room = None
            self.pressure = 0.0 if self._fun_smooth > self.cfg.lp_eps else self.pressure + 1.0
            if self.pressure >= self.cfg.flip_at:
                self.slow_message()
            return
        elif self.cfg.flip == "retarget":
            a = 1.0 / self.cfg.fun_window
            self._fun_smooth += a * (self._fun_now - self._fun_smooth)
            self.pressure = 0.0 if self._fun_smooth > self.cfg.lp_eps else self.pressure + 1.0
            if self.pressure >= self.cfg.flip_at:
                self.retarget_now()
            return
        elif self.cfg.flip == "stale":
            q = self._lp_bits
            q.append(bits)
            if len(q) < q.maxlen:  # type: ignore[operator]
                return
            xs = list(q)
            h = len(xs) // 2
            lp = float(np.mean(xs[:h]) - np.mean(xs[h:]))
            self.pressure = 0.0 if lp > self.cfg.lp_eps else self.pressure + 1.0
        if self.pressure >= self.cfg.flip_at:
            self.flip_now()

    def _know_myself(self, place: Place, action: str, option: str, bits: float) -> None:
        """Predict its own surprise; a large miss makes it look longer."""
        key = (self.canon(place), action)
        expect = self.meta.get(key)
        self.meta[key] = bits if expect is None else expect + 0.2 * (bits - expect)
        if expect is None:
            return
        self.meta_err.append(abs(bits - expect))
        if self.step % 2000 == 0 and self.meta_err:
            self.meta_err_by_2000.append(round(float(np.mean(self.meta_err)), 3))
        if self.cfg.look and bits - expect > self.cfg.look_margin and not self._look_left:
            self._look_left, self._look_at = self.cfg.look, option
            self.looks += 1

    def gap(self, p: Place) -> float:
        """Surprise still to learn at a place: its recent level above its best (floor). An unseen
        place's gap is the prior: the mean first-visit surprise of places so far."""
        q = self.place_surprise.get(self.canon(p))
        if not q:
            return float(np.mean(list(self.place_first.values()))) if self.place_first else 1.0
        xs = list(q)
        now = float(np.mean(xs[-3:]))
        return max(0.0, now - float(min(xs)))

    def best_frontier(self, frontiers: list[Place]) -> tuple[Place, float]:
        """The frontier with the most left to learn. What a frontier offers is mostly behind its
        untried exits, which are unseen: each carries the unseen-place prior, shared over four."""
        prior = float(np.mean(list(self.place_first.values()))) if self.place_first else 1.0

        def frontier_gap(p: Place) -> float:
            untried = sum(self._untried(p, d) for d in ("up", "down", "left", "right"))
            return self.gap(p) + prior * untried / 4

        best = max(frontiers, key=frontier_gap)
        return best, frontier_gap(best)

    def _learned_flip(self) -> None:
        """Leaving as a choice it learns the worth of. Every `decide_every` steps it is in a
        state (how much it is learning now, how long since that last rose) and picks stay or
        leave by what each has paid there before (fun over the following window), with a bonus
        for trying the less tried. Leave sets the target to the best frontier. No threshold."""
        f = self._fun_smooth
        if f > self._fun_peak:
            self._fun_peak, self._since_rise = f, 0
        else:
            self._since_rise += 1
            self._fun_peak *= 0.999
        self._reward += self._fun_now
        if self.step % self.cfg.decide_every:
            return
        if self._last_choice is not None:
            ctx, act = self._last_choice
            n = self._q_n.get((ctx, act), 0) + 1
            q = self._q.get((ctx, act), 0.0)
            self._q[(ctx, act)] = q + (self._reward - q) / n
            self._q_n[(ctx, act)] = n
        self._reward = 0.0
        fbin = int(np.digitize(f, [1e-3, 1e-2, 1e-1]))
        tbin = int(np.digitize(self._since_rise, [250, 1000, 4000]))
        ctx = (fbin, tbin)

        def value(a: str) -> float:
            n = self._q_n.get((ctx, a), 0)
            if n == 0:
                return float("inf")  # try each once in every state
            return self._q.get((ctx, a), 0.0) + 1.0 / np.sqrt(n + 1)

        act = max(("leave", "stay"), key=value)
        if act == "leave" and self._here is not None:
            _, _, frontiers = self._search(self._here)
            if frontiers:
                best, g = self.best_frontier(frontiers)
                if self.cfg.leave_pick == "least_visited":
                    # Leave for where it has been least: the visits it already counts around each
                    # frontier, so the pull is outward without a new rule.
                    best = min(
                        frontiers,
                        key=lambda p: sum(self.visits.get(q, 0.0) for q in self.region(p)),
                    )
                self._target = best
                self._led = True
                self.flips.append(self.step)
                self.flip_gaps.append(round(g, 3))
            else:
                act = "stay"
        self._last_choice = (ctx, act)

    def _assign_room(self, place: Place) -> None:
        """Its own rooms: a press whose screen jump stands far above the usual one (a door's
        fade) crosses into another room; otherwise a new place joins the room it was reached
        from. Without a jump signal (RAM places) the map id is the room."""
        if self.jump is None:
            room = place[0]
        else:
            z = self._sense_z("_jump", self.jump)
            known = self.room_of.get(place)
            if known is not None:
                room = known
            elif z > self.cfg.room_jump_z:
                room = max(self.room_of.values(), default=0) + 1
            else:
                room = self._room
        new_room = room not in self._rooms
        self._rooms.add(room)
        self.room_of.setdefault(place, room)
        if room != self._room:
            row = self.room_trans.setdefault(self._room, {})
            n, k = sum(row.values()), len(row)
            # Witten-Bell: a never-seen move out of this room takes mass k / (n + k)
            p = row[room] / (n + k) if room in row else (max(k, 1) / (n + k) if n else 1.0)
            if room not in row and n:
                p /= max(1, len(self._rooms) - k)
            bits = float(-np.log2(max(p, 1e-6)))
            row[room] = row.get(room, 0) + 1
            self.slow_bits.append((self.step, round(bits, 3)))
            self._say("up", "news", {"from": self._room, "to": room, "new": new_room}, bits)
            self.room_links.setdefault(self._room, set()).add(room)
            self.room_links.setdefault(room, set()).add(self._room)
        self._room = room

    def _say(self, way: str, kind: str, what: dict[str, object], bits: float = 0.0) -> None:
        self.msg_counts[f"{way}:{kind}"] = self.msg_counts.get(f"{way}:{kind}", 0) + 1
        if len(self.msg_log) < 20000:
            self.msg_log.append(
                {
                    "step": self.step,
                    "way": way,
                    "kind": kind,
                    **what,
                    "bits": round(bits, 3),
                    "fast_fun": round(self._fun_smooth, 4),
                    "fast_surprise": round(float(self._all_surprise[-1]), 3)
                    if self._all_surprise
                    else None,
                }
            )

    def hear(
        self, symbol: int, said: dict[str, object] | None = None, confidence: float = 1.0
    ) -> None:
        """A symbol from the partner: a bare id. It listens for up to `listen_window` steps,
        weighted by how sure the sender was (precision weighting)."""
        self.crying = self.news = False
        window = max(5, round(self.cfg.listen_window * min(max(confidence, 0.0), 1.0)))
        self.heard, self._heard_left = symbol, window
        self._say("down", "symbol", {"symbol": symbol, "listen": window, **(said or {})})

    def no_answer(self, said: dict[str, object] | None = None) -> None:
        """The partner looked and had nothing it was sure of: it stays quiet."""
        self.crying = self.news = False
        self._say("down", "pass", said or {})

    def _listen_option(self, s: GameState) -> str | None:
        if self.heard is None or self._heard_left <= 0 or s.in_battle or s.text:
            return None
        sym = self.heard
        total = sum(self.sym_n.get((sym, a), 0) for a in RAW)

        def worth(a: str) -> float:
            n = self.sym_n.get((sym, a), 0)
            if n == 0:
                return float("inf")
            return self.sym_q.get((sym, a), 0.0) + np.sqrt(2 * np.log(total + 1) / n)

        ws = [worth(a) for a in RAW]
        best = max(ws)
        picks = [a for a, w in zip(RAW, ws, strict=True) if w == best]
        act = picks[int(self.rng.integers(len(picks)))]
        self._heard_act = act
        self.heard_followed += 1
        return act

    def _listen_learn(self, place: Place) -> None:
        if self.heard is None or self._heard_act is None:
            return
        key = (self.heard, self._heard_act)
        r = self._fun_now + self._novelty(place)  # did doing that, after this sound, pay?
        n = self.sym_n.get(key, 0) + 1
        self.sym_q[key] = self.sym_q.get(key, 0.0) + (r - self.sym_q.get(key, 0.0)) / n
        self.sym_n[key] = n
        self._heard_act = None
        self._heard_left -= 1
        if self._heard_left <= 0:
            self.heard = None

    def _sr_learn(self, a: Place, b: Place) -> None:
        g, lr = self.cfg.td_gamma, self.cfg.td_lr
        row = self.M.get(a, {})
        nxt = self.M.get(b, {})
        err = abs(1.0 - row.get(a, 0.0))  # rough size: its own occupancy should be about 1+
        new = {k: (1 - lr) * v for k, v in row.items()}
        new[a] = new.get(a, 0.0) + lr
        for k, v in nxt.items():
            new[k] = new.get(k, 0.0) + lr * g * v
            err += abs(g * v - row.get(k, 0.0)) / max(1, len(nxt))
        if len(new) > self.cfg.sr_keep:
            new = dict(sorted(new.items(), key=lambda kv: -kv[1])[: self.cfg.sr_keep])
        self.M[a] = new
        self.sr_err.append(err)

    def sr_replay(self) -> None:
        keys = [(k, v) for k, v in self.edges.items() if v != k[0]]
        if not keys:
            return
        idx = self.rng.integers(len(keys), size=min(self.cfg.sr_replay, 4 * len(keys)))
        for i in idx:
            (here, _), there = keys[int(i)]
            self._sr_learn(here, there)

    def sr_option(self, s: GameState, target: Place) -> str | None:
        """Head for `target` with the successor map alone: the move whose remembered next place
        leads to the target most. With no lead at all, try a move not yet tried."""
        here = (s.map_id, s.x, s.y)
        dirs = ("up", "down", "left", "right")
        best, score = None, 0.0
        for d in dirs:
            nxt = self.edges.get((here, d))
            if nxt is None or nxt == here:
                continue
            v = 1.0 if nxt == target else self.M.get(nxt, {}).get(target, 0.0)
            v += 1e-6 * float(self.rng.random())
            if v > score:
                best, score = d, v
        if best is None:
            untried = [d for d in dirs if self._untried(here, d)] or list(dirs)
            best = untried[int(self.rng.integers(len(untried)))]
        return f"step_{best}"

    def _room_hops(self, start: int) -> dict[int, int]:
        hops, todo = {start: 0}, deque([start])
        while todo:
            r = todo.popleft()
            for n in self.room_links.get(r, ()):
                if n not in hops:
                    hops[n] = hops[r] + 1
                    todo.append(n)
        return hops

    def slow_message(self) -> None:
        """The slow level speaks, once, because the fast level is stuck: head for that room."""
        self.pressure = 0.0
        here = self._here
        if here is None:
            return
        self._say("up", "cry", {"room": self._room})
        if self.cfg.slow_silent:
            return
        _, _, frontiers = self._search(here)
        if not frontiers:
            self.held_no_frontier += 1
            self.held += 1
            return
        rooms: dict[int, list[Place]] = {}
        for p in frontiers:
            rooms.setdefault(self.room_of.get(p, self._room), []).append(p)
        hops = self._room_hops(self._room)
        total = sum(self.room_n.values())

        def worth(r: int) -> float:
            n = self.room_n.get(r, 0)
            if n == 0:
                return float("inf")  # a room never sent to: try it once
            bonus = np.sqrt(2 * np.log(total + 1) / n)
            return (self.room_q.get(r, 0.0) + bonus) * self.cfg.slow_gamma ** hops.get(r, 9)

        def key(r: int) -> tuple[float, float]:
            return (worth(r), -hops.get(r, 9))

        room = max(rooms, key=key)
        self._target = min(
            rooms[room], key=lambda p: sum(self.visits.get(q, 0.0) for q in self.region(p))
        )
        self._led = True
        w = worth(room)
        self._say(
            "down",
            "expect",
            {
                "room": room,
                "place": list(self._target),
                "hops": hops.get(room, None),
                "worth": None if w == float("inf") else round(w, 3),
                "rooms_offered": len(rooms),
            },
        )
        self._msg_room, self._msg_left, self._msg_reward = room, self.cfg.fun_window, 0.0
        self.messages.append(self.step)
        self.flips.append(self.step)

    def retarget_now(self) -> None:
        """The proved flip: change where data comes from, delete nothing."""
        self.pressure = 0.0
        here = self._here
        if here is None:
            return
        _, _, frontiers = self._search(here)
        if not frontiers:
            self.held_no_frontier += 1  # nothing left untried that it can reach: stay
            self.held += 1
            return
        best, g = self.best_frontier(frontiers)
        c, k = self.cfg.learn_c, self.cfg.horizon
        stay = k * max(self._fun_smooth, 0.0)  # what staying earns over the horizon
        self.flip_gaps.append(round(g, 3))
        if g * (1 - c**k) > stay:
            self.flips.append(self.step)
            self._target = best
            self._led = True
        else:
            self.held_no_gap += 1  # flat, but nowhere worth going: stay
            self.held += 1

    def flip_now(self) -> None:
        """The pile gives way: replay, then prune the weakest share of what was built."""
        self.flips.append(self.step)
        self.pressure = 0.0
        if self.cfg.flip != "stale":  # the proved flip only leaves; no replay
            for ep in sorted(self.store.kept, key=lambda e: e.surprise, reverse=True)[:50]:
                for t in ep.transitions:
                    self.pred.learn(t, self.cfg.recall_weight)
        walls = sorted(
            (k for k, v in self.edges.items() if v == k[0]),
            key=lambda k: self._wall_at.get(k, 0),
        )
        for k in walls[: int(len(walls) * self.cfg.prune)]:
            del self.edges[k]
            self._blocked.pop(k, None)
        skills = sorted(self.skills.skills.items(), key=lambda kv: kv[1].gain)
        for run, _ in skills[: int(len(skills) * self.cfg.prune)]:
            del self.skills.skills[run]
        self.forget(1.0 - self.cfg.prune)
        self._target = None
        if self.cfg.flip == "boredom":
            self._bare_until = self.step + self.cfg.harness_off
        if self.cfg.flip == "stale":
            for p in set(self._recent_places):
                self.visits[p] = self.visits.get(p, 0.0) * self.cfg.leave + 1.0

    def place_progress(self, p: Place) -> float:
        """Learning progress at one place: how much its surprise fell over its recent visits."""
        q = self.place_surprise.get(p)
        if not q or len(q) < q.maxlen:  # type: ignore[operator]
            return 0.0
        xs = list(q)
        half = len(xs) // 2
        return float(np.mean(xs[:half]) - np.mean(xs[half:]))

    def region(self, p: Place) -> list[Place]:
        """A place and the places one learned move away."""
        out = [p]
        for d in ("up", "down", "left", "right"):
            n = self.edges.get((p, d))
            if n is not None and n != p:
                out.append(n)
        return out

    def region_progress(self, p: Place) -> float:
        return float(sum(self.place_progress(q) for q in self.region(p)))

    def fun_split(self) -> dict[str, float]:
        """Fun two ways (trajectory_fun_splits): the drop in one running signal (first 1000
        steps against the last 1000), and the drop place by place summed (each place's first
        visit against its latest). The running signal also falls when it simply walks somewhere
        quieter, so the gap between the two is the dark-room term."""
        running = (
            float(np.mean(self._first_surprise) - np.mean(self._all_surprise))
            if self._first_surprise
            else 0.0
        )
        regional = sum(
            max(0.0, self.place_first[p] - q[-1])
            for p, q in self.place_surprise.items()
            if len(q) >= 2
        )
        return {
            "places": len(self.place_surprise),
            "running_drop_bits": round(running, 3),
            "regional_fun_bits": round(float(regional), 1),
        }

    def _novelty(self, p: Place) -> float:
        return 1.0 / np.sqrt(1.0 + self.visits.get(p, 0.0))

    def _qnav(self, here: Place, d: str) -> float:
        nxt = self.edges.get((here, d))
        vmax = 1.0 / (1.0 - self.cfg.td_gamma)
        if nxt is None:
            return vmax  # an exit never tried: unknown, so worth the most it could be
        return self._novelty(nxt) + self.cfg.td_gamma * self.V.get(nxt, vmax)

    def td_option(self, s: GameState) -> str | None:
        here = (s.map_id, s.x, s.y)
        dirs = ("up", "down", "left", "right")
        qs = np.array([self._qnav(here, d) for d in dirs]) + 1e-6 * self.rng.random(4)
        return f"step_{dirs[int(qs.argmax())]}"

    def _td_learn(self, here: Place, d: str) -> None:
        if (here, d) in self.edges:
            v = self.V.get(here, 1.0 / (1.0 - self.cfg.td_gamma))
            best = max(self._qnav(here, e) for e in ("up", "down", "left", "right"))
            self.V[here] = v + self.cfg.td_lr * (best - v)

    def replay(self) -> None:
        """Sweep its own map: back values up along remembered moves (as the hippocampus does in
        rest). This is how far-off unknowns come to pull it, step by step."""
        keys = list(self.edges)
        if not keys:
            return
        idx = self.rng.integers(len(keys), size=min(self.cfg.replay_n, 4 * len(keys)))
        for i in idx:
            here, d = keys[int(i)]
            self._td_learn(here, d)

    def frontier_option(self, s: GameState) -> str | None:
        """Walk toward a place where some direction has never been tried, on its own learned map.

        Breadth-first over the moves it has seen, collecting frontier places. Each is scored by
        distance, plus a cost for maps it has already spent a lot of time on, minus a pull toward
        maps where it is still learning (learning progress). The pull toward progress is what
        takes it out of a house it knows well, toward Route 1 and Viridian. It keeps its target
        until it gets there, so it does not dither between two frontiers.
        """
        start = (s.map_id, s.x, s.y)
        dirs = ("up", "down", "left", "right")
        dist, first_step, frontiers = self._search(start)
        self.n_frontiers = len(frontiers)
        if not frontiers:
            self._target = None
            return None
        if self._target not in frontiers:
            band = hp_band(s)

            def cost(p: tuple[int, int, int]) -> float:
                if self.cfg.region_lp:
                    seen = sum(self.visits.get(q, 0.0) for q in self.region(p))
                    worn = self.cfg.map_cost * float(np.log1p(seen))
                    pull = self.region_progress(p)
                else:
                    worn = self.cfg.map_cost * float(np.log1p(self.map_visits.get(p[0], 0.0)))
                    pull = self.map_progress(p[0])
                danger = self.drives.map_danger(p[0], band) if self.cfg.drives else 0.0
                return (
                    dist[p] + worn + self.cfg.danger_cost * danger - self.cfg.progress_pull * pull
                )

            self._target = min(frontiers, key=cost)
        target = self._target
        assert target is not None
        if target == start:
            untried = [d for d in dirs if self._untried(start, d)] or list(dirs)
            self._target = None
            return f"step_{untried[int(self.rng.integers(len(untried)))]}"
        d = first_step[target]
        return f"step_{d}" if d else None

    def _search(
        self, start: tuple[int, int, int], through_frontiers: bool = False
    ) -> tuple[
        dict[tuple[int, int, int], int],
        dict[tuple[int, int, int], str | None],
        list[tuple[int, int, int]],
    ]:
        """Breadth-first over the moves it has learned: distance and first step to each known
        place, and the frontier places (some direction never tried). The frontier planner stops at
        a frontier; a route to a known place (a heal place) goes through them."""
        dirs = ("up", "down", "left", "right")
        first_step: dict[tuple[int, int, int], str | None] = {start: None}
        dist = {start: 0}
        queue: deque[tuple[int, int, int]] = deque([start])
        frontiers: list[tuple[int, int, int]] = []
        while queue and len(dist) < 5000:
            place = queue.popleft()
            if any(self._untried(place, d) for d in dirs):
                frontiers.append(place)
                if not through_frontiers:
                    continue
            for d in dirs:
                nxt = self.edges.get((place, d))
                if nxt is None:
                    continue
                if nxt not in dist:
                    dist[nxt] = dist[place] + 1
                    first_step[nxt] = first_step[place] or d
                    queue.append(nxt)
        return dist, first_step, frontiers

    def heal_option(self, s: GameState) -> str | None:
        """With low HP, walk to the nearest place where it has healed before and press A there,
        facing the way it faced then (one short press turns without moving). A heal place that
        has failed eight times since it last worked is dropped, so a place that healed once by
        chance (Oak after the first battle) cannot hold it forever."""
        if not self.drives.heals:
            return None
        start = (s.map_id, s.x, s.y)
        if start in self.drives.heals:
            tries = self._heal_tries.get(start, 0) + 1
            self._heal_tries[start] = tries
            if tries > 8:
                del self.drives.heals[start]
                del self._heal_tries[start]
                return None
            facing = self.drives.heals[start]
            return "a" if self.drives.facing == facing else facing
        dist, first_step, _ = self._search(start, through_frontiers=True)
        known = [p for p in self.drives.heals if p in dist]
        if not known:
            return None
        d = first_step[min(known, key=lambda p: dist[p])]
        return f"step_{d}" if d else None

    def revisit_option(self, s: GameState) -> str | None:
        """After a story change: walk to the nearest place where it was answered before and has
        not listened since the change, face the way it faced then, and press A."""
        if self._revisit_spent >= self.cfg.revisit_budget:
            return None
        waiting = {
            self.canon(p): f for p, f in self.talks.items() if self._talked.get(p, -1) < self.epoch
        }
        if not waiting:
            return None
        start = (s.map_id, s.x, s.y)
        self._revisit_spent += 1
        if start in waiting:
            tries = self._talk_tries.get(start, 0) + 1
            self._talk_tries[start] = tries
            if tries > 4:  # nobody there any more: count it as heard
                self._talked[start] = self.epoch
                self._talk_tries.pop(start, None)
                return None
            facing = waiting[start]
            return "a" if self.drives.facing == facing else facing
        dist, first_step, _ = self._search(start, through_frontiers=True)
        known = [p for p in waiting if p in dist]
        if not known:
            return None
        d = first_step[min(known, key=lambda p: dist[p])]
        return f"step_{d}" if d else None

    def choose(self, s: GameState) -> str:
        if self._look_left and self._look_at is not None:
            self._look_left -= 1
            self.mode = "look"
            return self._look_at
        if self.cfg.errands and not s.text and not s.in_battle:
            if self._poke is not None:
                self._poke = None
                self.mode = "poke"
                return "a"
            if self.epoch:
                option = self.revisit_option(s)
                if option:
                    self.mode = "errand"
                    return option
        if self._heal_rest:
            self._heal_rest -= 1
        elif self.cfg.drives and not s.text and self.drives.wants_heal(s):
            option = self.heal_option(s)
            if option:
                self._heal_spent += 1
                if self._heal_spent > 300:  # heading to heal is not working: give up for a while
                    self._heal_spent, self._heal_rest = 0, 1000
                self.mode = "heal"
                return option
        bare = self.step < self._bare_until
        heard = self._listen_option(s)
        if heard:
            self.mode = "listen"
            return heard
        if self._led and not self.cfg.explore and not s.in_battle and not s.text:
            # A flip set a target and there is no planner: the flip alone walks it there. A
            # move it once saw can fail here (an aliased place, an NPC): after `led_patience`
            # leads that leave it where it was, that move is dropped from here and the target
            # with it, or it would press into the wall for good (flip6: 45k-181k steps).
            here = (s.map_id, s.x, s.y)
            self._led_still = self._led_still + 1 if here == self._led_at else 0
            self._led_at = here
            if self.cfg.navigator == "sr" and self._target is not None:
                if here == self._target:
                    self._say("up", "arrived", {"place": list(here), "room": self._room})
                    self._led, self._target = False, None
                    option = None
                else:
                    option = self.sr_option(s, self._target)
            else:
                option = self.frontier_option(s)
            if option and self._led_still >= self.cfg.led_patience:
                d = option.removeprefix("step_")
                self.edges.pop((here, d), None)
                self.led_giveups += 1
                if self.cfg.flip == "slow":
                    self._say("up", "gave_up", {"place": list(here), "room": self._room})
                self._led, self._target, self._led_still = False, None, 0
                option = None
            if option and self._target is not None:
                self.mode = "led"
                return option
            self._led = False
        explore = self.cfg.explore and not bare and not s.in_battle and not s.text
        if explore and self.rng.random() > self.cfg.epsilon:
            option = self.td_option(s) if self.cfg.navigator == "td" else self.frontier_option(s)
            if option:
                self.mode = "frontier"
                return option
        self.mode = "curious"
        opts = RAW if self.cfg.raw_buttons or bare else available(s)
        if not self.cfg.macros:
            opts = tuple(o for o in opts if o not in BATTLE_ONLY)
        h = np.array([self.score(s, first_action(o)) - self.risk(s, o) for o in opts])
        p = np.exp((h - h.max()) / max(self.cfg.temperature, 1e-6))
        return opts[int(self.rng.choice(len(opts), p=p / p.sum()))]

    def score(self, s: GameState, action: str) -> float:
        """Curiosity: how unsure it is what the action does, plus a pull toward places it has
        rarely been. Without the pull, a model that has learned its room well has nothing left to
        be curious about and settles there (the dark-room problem)."""
        guess, h_map = self.pred.next_place(s, action)
        visits = self.visits.get(guess, 0.0) if guess else 0.0
        return self.pred.expected(s, action) + h_map + self.cfg.novelty / np.sqrt(1.0 + visits)

    def risk(self, s: GameState, option: str) -> float:
        """The pragmatic term: score lost for the learned chance this option ends in fainting."""
        return self.cfg.risk_weight * self.drives.p_faint(s, option) if self.cfg.drives else 0.0

    def _decay(self) -> None:
        self._since_decay += 1
        if self.cfg.decay < 1.0 and self._since_decay >= 25:
            for m in self.pred.models.values():
                m.decay(self.cfg.decay**self._since_decay)
            self._since_decay = 0

    def forget(self, factor: float) -> None:
        """Time passing between sessions: the predictors fade, kept episodes do not."""
        for m in self.pred.models.values():
            m.decay(factor)
        for place in self.visits:
            self.visits[place] *= factor

    def _learn_edge(self, prev: GameState, action: str, cur: GameState) -> None:
        """Learn what a walk press does from a place, for the planner's map.

        A press that goes nowhere is not trusted at once: it may only have turned AUTOMAT to
        face that way, an NPC may have been in the way, or it may be a door whose warp has not
        shown in RAM yet (the fade takes longer than one step). So a wall needs three blocked
        presses, a move once seen is kept, and a map change that shows up a step or two after a
        blocked press is credited to that press. Before this, every door read as a wall after
        one press, the planner's map fell apart into single rooms, and with no frontier left it
        sat in Blue's house for 12,000 options.
        """
        if not (prev.started and cur.started):
            return  # the intro's menus are not places
        here = (prev.map_id, prev.x, prev.y)
        there = (cur.map_id, cur.x, cur.y)
        walk = action in ("up", "down", "left", "right") and not prev.text and not prev.in_battle
        if there != here:
            late_warp = (
                self._pending is not None and self._pending[0] == here and cur.map_id != prev.map_id
            )
            if late_warp and self._pending is not None:
                # A door's warp, showing a step or two after the press that took it, whatever
                # was pressed in between (often the frontier's next step, which would otherwise
                # be credited with the door). The press was not blocked after all: without
                # clearing its count, every third trip through a door forgot the door.
                self.edges[self._pending] = there
                for key in self._since_pending:  # presses swallowed by the fade: not blocks
                    self._fails.pop(key, None)
                    self._blocked.pop(key, None)
            elif walk:
                self.edges[(here, action)] = there
                self._fails.pop((here, action), None)
                if self.cfg.merge_places:
                    self._check_merge(here, action, there)
            self._pending = None
            self._since_pending = []
            return
        if not walk:
            return
        key = (here, action)
        if self._pending is None or self._pending[0] != here or len(self._since_pending) > 3:
            self._pending, self._since_pending = key, []  # the press a late warp belongs to
        self._since_pending.append(key)
        if self.edges.get(key, here) != here:
            if not self.cfg.forget_failed:
                return
            # It has moved this way before: a block now is a turn, an NPC, or a one-way ledge it
            # once jumped. Three blocks in a row and the move is forgotten, to be relearned.
            self._fails[key] = self._fails.get(key, 0) + 1
            if self._fails[key] >= 3:
                del self.edges[key]
                self._fails.pop(key)
            return
        self._blocked[key] = self._blocked.get(key, 0) + 1
        if self._blocked[key] >= 3:
            if self.cfg.errands and key not in self.edges:
                self._poke = action
            self.edges[key] = here
            self._wall_at[key] = self.step

    def canon(self, place: tuple[int, int, int]) -> tuple[int, int, int]:
        """The place a merged duplicate now stands for."""
        while place in self.alias:
            place = self.alias[place]
        return place

    def _check_merge(self, here: Place, action: str, there: Place) -> None:
        """Two places are one spot if pressing two different directions from each leads to the
        same places. On the latent map a tile can show as several places (which way the player
        faces, a screen caught mid-scroll), and then a blocked step never becomes a wall. Moves
        decide what sight cannot: where you can go from here is what a place is."""
        seen = self._incoming.setdefault((there, action), set())
        for other in list(seen):
            other = self.canon(other)
            if other == here:
                continue
            shared = 0
            for d in ("up", "down", "left", "right"):
                a, b = self.edges.get((here, d)), self.edges.get((other, d))
                if a is not None and a == b and a not in (here, other):
                    shared += 1
            if shared >= 2:
                keep, drop = (
                    (here, other)
                    if self.visits.get(here, 0) >= self.visits.get(other, 0)
                    else (other, here)
                )
                self._merge(keep, drop)
                here = keep
        seen.add(here)

    def _merge(self, keep: Place, drop: Place) -> None:
        self.alias[drop] = keep
        self.merges += 1
        for d in ("up", "down", "left", "right"):
            nxt = self.edges.pop((drop, d), None)
            if nxt is not None and (keep, d) not in self.edges:
                self.edges[(keep, d)] = keep if nxt == drop else nxt
        for key, nxt in list(self.edges.items()):
            if nxt == drop:
                self.edges[key] = keep
        self.visits[keep] = self.visits.get(keep, 0.0) + self.visits.pop(drop, 0.0)
        for seen in self._incoming.values():
            if drop in seen:
                seen.discard(drop)
                seen.add(keep)
        if drop in self.drives.heals:
            self.drives.heals.setdefault(keep, self.drives.heals.pop(drop))
        if self._target == drop:
            self._target = keep

    def _untried(self, place: tuple[int, int, int], d: str) -> bool:
        """Never tried, or a wall it has not checked for a long time. A person or a moving NPC
        standing in a narrow gap reads as a wall; without a second look, one could seal off the
        rest of Route 1 for good."""
        nxt = self.edges.get((place, d))
        if nxt is None:
            return True
        if not self.cfg.wall_ttl:
            return False
        return nxt == place and self.step - self._wall_at.get((place, d), 0) > self.cfg.wall_ttl

    def feel(
        self,
        prev: GameState,
        action: str,
        cur: GameState,
        option: str,
        senses: dict[str, float] | None = None,
    ) -> StepRecord:
        self.step += 1
        place = (cur.map_id, cur.x, cur.y)
        self.visits[place] = self.visits.get(place, 0.0) + 1.0
        self.map_visits[cur.map_id] = self.map_visits.get(cur.map_id, 0.0) + 1.0
        self._learn_edge(prev, action, cur)
        if self.cfg.navigator == "sr" and prev.started and cur.started:
            a, b = (prev.map_id, prev.x, prev.y), (cur.map_id, cur.x, cur.y)
            if a != b:
                self._sr_learn(a, b)
            if self.step % self.cfg.replay_every == 0:
                self.sr_replay()
                if self.sr_err:
                    self.sr_err_by_2000.append(round(float(np.mean(self.sr_err)), 4))
        if self.cfg.navigator == "td":
            if action in ("up", "down", "left", "right"):
                self._td_learn((prev.map_id, prev.x, prev.y), action)
            if self.step % self.cfg.replay_every == 0:
                self.replay()
        ts = transitions(prev, action, cur)
        surprise = self.pred.step(ts)
        q = self.map_surprise.setdefault(cur.map_id, deque(maxlen=2 * self.cfg.lp_window))
        q.append(sum(surprise.values()))
        here = self.canon(place)
        pq = self.place_surprise.setdefault(here, deque(maxlen=2 * self.cfg.region_window))
        if not pq:
            self.place_first[here] = sum(surprise.values())
        pq.append(sum(surprise.values()))
        self._all_surprise.append(sum(surprise.values()))
        self._recent_places.append(place)
        self._here = place
        if self.cfg.flip == "slow":
            self._assign_room(place)
        if self.cfg.flip in ("retarget", "learned", "slow", "partner"):
            self._fun_now = max(0.0, self.region_progress(self.canon(place)))
        if self.heard is not None:
            self._listen_learn(place)
        if self.cfg.flip == "partner":
            bits = sum(surprise.values())
            z = self._sense_z("_self", bits)
            if (
                z > self.cfg.news_z
                and not self.crying
                and self.heard is None
                and self.step - self._news_at > self.cfg.news_gap
            ):
                self.news, self._news_at = True, self.step
                self._say("up", "news", {"z": round(z, 2)}, bits)
        if (
            self.cfg.sleep
            and self.step - self._woke > self.cfg.sleep_gap
            and len(self._all_surprise) == self._all_surprise.maxlen
            and float(np.mean(self._all_surprise)) < self.cfg.sleep_floor
        ):
            self.sleep_now()
        if self.cfg.flip:
            self._build_pressure(sum(surprise.values()), senses)
        self._know_myself((prev.map_id, prev.x, prev.y), action, option, sum(surprise.values()))
        if len(self._first_surprise) < 1000:
            self._first_surprise.append(sum(surprise.values()))
        self._decay()
        progress = {}
        for slot, bits in surprise.items():
            lp = self.meter.update(slot, bits)
            if lp is not None:
                progress[slot] = lp
            self.sheets.credit(slot, bits, lp) if slot.startswith("mon:") else None
        changes: list[Change] = diff(prev, cur)
        flag = self.stuck.update(cur)
        if flag:
            changes.append(flag)
        self.sheets.observe(cur, changes)
        self.drives.observe(prev, action, option, cur, changes)
        if self.cfg.errands:
            self._errands(prev, action, cur, changes)
        if self.drives.healed:
            self._heal_tries.pop((cur.map_id, cur.x, cur.y), None)
            self._heal_spent = 0
        by_senses = self.cfg.senses_cut and senses is not None
        closed, reason = self.store.observe(
            self.step,
            cur.map_id,
            cur.text,
            ts,
            senses if by_senses and senses is not None else surprise,
            changes,
            sum(progress.values()),
            hard_edges=not by_senses,
        )
        if closed:
            self.sheets.attach_episode(closed.id, [s for s in closed.slots if s.startswith("mon:")])
        recalled = []
        if self.cfg.memory and reason and reason.startswith("surprise:"):
            for ep in self.store.recall(cur.map_id):
                for t in ep.transitions:
                    self.pred.learn(t, self.cfg.recall_weight)
                recalled.append(ep.id)
        return StepRecord(
            self.step,
            option,
            action,
            cur.map_id,
            (cur.x, cur.y),
            surprise,
            progress,
            [c.kind for c in changes],
            recalled,
        )

    def _errands(self, prev: GameState, action: str, cur: GameState, changes: list[Change]) -> None:
        here = self.canon((prev.map_id, prev.x, prev.y))
        opened = not prev.text and bool(cur.text) and not prev.in_battle and not cur.in_battle
        talked = action == "a" and opened
        noticed = False
        if talked:
            before = self._heard.get(here)
            if before is not None and before != cur.text:
                noticed = True  # someone it knew says something new
            self._heard[here] = cur.text
            self.talks[here] = self.drives.facing
            if self._talked.get(here, -1) < self.epoch and self.epoch:
                self.revisits += 1
            self._talked[here] = self.epoch
            self._talk_tries.pop(here, None)
        elif opened and action != "a" and cur.text not in self._texts:
            noticed = True  # words it never saw, unasked: someone called out to it
        if opened:
            self._texts.add(cur.text)
        if self.cfg.story_signal == "flags":
            changed = any(c.kind == "story_flags" for c in changes)
        else:
            changed = noticed and self.step - self._last_change > 300
        if changed:
            self._last_change = self.step
            self.epoch += 1
            self._revisit_spent = 0
            for place, facing in self.talks.items():  # whoever stood there may have moved
                key = (self.canon(place), facing)
                if self.edges.get(key) == key[0]:
                    del self.edges[key]
                    self._blocked.pop(key, None)

    def play(self, start: GameState, act: Act, n_options: int) -> list[StepRecord]:
        records: list[StepRecord] = []
        prev = start
        for _ in range(n_options):
            option = self.choose(prev)
            self.skills.observe(option, self.step)
            for action, cur in run_option(option, prev, act):
                records.append(self.feel(prev, action, cur, option))
                prev = cur
        return records

    def best_candidate(self) -> dict[str, Any]:
        """The option run closest to becoming a skill, and how far below the floor it is."""
        g = self.skills.gains()
        if not g:
            return {}
        run, gain = max(g.items(), key=lambda kv: kv[1])
        return {"run": "+".join(run), "gain": round(gain, 1), "floor": self.skills.floor}

    def summary(self) -> dict[str, Any]:
        return {
            "episodes_kept": len(self.store.kept),
            "skills": sorted(s.name for s in self.skills.skills.values()),
            "skills_born": len(self.skills.born),
            "skills_dissolved": len(self.skills.dissolved),
            "skills_across_tasks": self.skills.across_tasks(),
            "favourite": self.sheets.favourite(),
            "tiles_known": len(self.visits),
            "doors_known": sorted(
                {(a[0], b[0]) for (a, _), b in self.edges.items() if a[0] != b[0]}
            ),  # by map id: always empty with a place map, where every map id is 0
            "best_candidate": self.best_candidate(),
            "fun": self.fun_split(),
            "sleeps": self.sleeps,
            "flips": self.flips,
            "flips_held": getattr(self, "held", 0),
            "led_giveups": getattr(self, "led_giveups", 0),
            "held_no_frontier": getattr(self, "held_no_frontier", 0),
            "held_no_gap": getattr(self, "held_no_gap", 0),
            "flip_gaps": getattr(self, "flip_gaps", [])[:50],
            "flip_values": {
                f"{c[0]}{c[1]}{a}": [round(v, 3), self._q_n[(c, a)]]
                for (c, a), v in sorted(getattr(self, "_q", {}).items())
            },
            "looks": self.looks,
            "slow": {
                "messages": len(getattr(self, "messages", [])),
                "messages_by_10000_steps": _per_block(getattr(self, "messages", []), 10000),
                "rooms": len(getattr(self, "_rooms", ())),
                "room_links": sum(len(v) for v in getattr(self, "room_links", {}).values()) // 2,
                "messages_by_kind": getattr(self, "msg_counts", {}),
                "heard_followed": getattr(self, "heard_followed", 0),
                "symbol_worth": {
                    f"{k[0]}:{k[1]}": [round(v, 3), self.sym_n[k]]
                    for k, v in sorted(getattr(self, "sym_q", {}).items())
                },
                "slow_surprise_by_room_change": [b for _, b in getattr(self, "slow_bits", [])][
                    :400
                ],
                "successor_error": getattr(self, "sr_err_by_2000", [])[::8],
                "successor_places": len(getattr(self, "M", {})),
                "room_worth": {
                    str(r): [round(v, 3), self.room_n[r]]
                    for r, v in sorted(getattr(self, "room_q", {}).items())
                },
            },
            "own_surprise_error_by_2000_steps": self.meta_err_by_2000,
            "errands": {
                "story_changes": self.epoch,
                "talk_places": len(self.talks),
                "revisits": self.revisits,
            },
            **self.drives.summary(),
        }


def _per_block(steps: list[int], size: int) -> list[int]:
    if not steps:
        return []
    out = [0] * (max(steps) // size + 1)
    for t in steps:
        out[t // size] += 1
    return out
