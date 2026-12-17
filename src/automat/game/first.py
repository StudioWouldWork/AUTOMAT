"""Prediction from first principles: the theory's own quantities, computed exactly.

If the laws of learning hold (docs: GENERALISED.md, UNIFIED.md in the theory files), they say
what the predictor has to compute, so this module derives it rather than training a network to
approximate it. Nothing here is pretrained and nothing reads the RAM; the RAM only scores the run.

- Surprise is code length: -log2 p(next screen | screen now, press), in bits.
- Symbols from the pixels' own structure. The screen is cut into its 8x8 blocks and each
  distinct block becomes a symbol the first time it is seen (exact hashing: a symbol is kept
  because it recurs, nucleation with nothing to tune). No knowledge of the game.
- The predictor is a Bayesian mixture over contexts, with counts, not gradient descent. For each
  cell, each expert predicts its next symbol from the press and one piece of local context (the
  cell itself, or a neighbour at distance 1 or 2, or the 4 neighbours together) with a
  Dirichlet-process estimator over a shared base. The experts are mixed by their evidence
  (posterior over experts), with fixed share so the mixture can switch: MDL for a source whose
  best model changes. "Keep what pays" is the posterior: an expert that does not shorten the
  code loses its weight.
- Fun is information gain: on each step, how much the code length of what was just seen fell by
  learning it (log p_after - log p_before). Noise pays nothing once its counts are large
  (`noisy_tv_pays_no_fun`), and an unseen context has its whole prior uncertainty to give, so
  curiosity falls out of the bound (`fun_bounded_by_regions`) and needs no bonus.
- Two levels, the same rule at both. Cells (above) learn what each press does locally. Whole
  screens are symbols too, one level up: a screen seen again is a place it can tell apart (a
  region, in the theory's POMDP sense), and a count model of (screen, press) -> next screen is
  its map, learned exactly. An untried press on a known screen still has its whole prior
  uncertainty to give, which is the "gap" the flip spec says to go for.
- Action: the press with the most *expected* information gain, in bits, computed in closed form
  from the counts: the cells' gain with `horizon` presses of lookahead on the likeliest next
  screen, plus the best discounted gain reachable along the screen map within `reach` presses.
- The flip, by the section 21 spec: pressure counts steps whose smoothed fun is below epsilon and
  resets on real learning. Epsilon and the window are set from the run's own data (a fraction of
  its long-run fun; twice the usual gap between learning events). A flip deletes nothing; it
  changes where data comes from: it searches the whole screen map, not just `reach` presses, for
  the untried press with the most to teach (the region with the
  largest gap it can predict) and commits to the path there.

What is still a choice: the context set (local neighbourhoods on the 8x8 grid), the Dirichlet
concentration, the fixed-share rate and the fraction for epsilon. They are generic to a grid
screen, not to Pokémon, and they are listed in FirstConfig.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.maps import map_name
from automat.game.state import BADGES as BADGE_NAMES

BUTTONS = ("up", "down", "left", "right", "a", "b", "start")
HALL_OF_FAME = 0x76
ROWS, COLS, CELL = 18, 20, 8
PAD = 2
MSG = (99, 99)  # stands for the symbol it is hearing (-1: none), in an expert's context
# Each expert: the offsets (dr, dc) whose symbols, with the press, make its context.
EXPERTS: tuple[tuple[tuple[int, int], ...], ...] = (
    (),
    ((0, 0),),
    ((-1, 0),),
    ((1, 0),),
    ((0, -1),),
    ((0, 1),),
    ((-2, 0),),
    ((2, 0),),
    ((0, -2),),
    ((0, 2),),
    ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)),
    (MSG, (0, 0)),  # what it is hearing, with the cell: a message is a context like any other
)
LOG2 = math.log(2)


@dataclass
class FirstConfig:
    rom: str = "roms/pokemon_red.gb"
    out: str = "runs/first"
    steps: int = 0  # 0: no cap
    seed: int = 0
    until: str = "gym"  # "gym": a badge or the Hall of Fame; "map": entering goal_map
    goal_map: int = 1
    alpha: float = 0.5  # starting Dirichlet-process concentration; then learned from data
    share: float = 0.01  # fixed share: how readily the mixture switches experts
    horizon: int = 2  # lookahead, in presses, on the most likely next screen
    discount: float = 0.9
    fun_window: int = 50  # smoothing of realized fun, in steps
    eps_frac: float = 0.1  # epsilon = this fraction of the long-run smoothed fun
    paid_rate: float = 0.02  # how fast each press's realized-to-forecast record moves
    reach: int = 12  # how far, in presses, it looks along the screen map each step
    flip_reach: int = 400  # and how far on a flip
    progress_every: int = 5000
    sync_every: int = 2000  # in a hive: steps between trading counts with the other bodies
    prune_every: int = 20000  # how often contexts that never paid are dropped (0: never)
    memory_mb: int = 0  # a budget for this process; over it, the upkeep price rises (0: none)
    # The partner: a pretrained world model on the GPU (MiniCPM-o), in its own thread. The two
    # pass messages asynchronously; the counting on the CPU never waits for it.
    partner: str = ""  # "", "random", "minicpm"
    news_z: float = 3.0  # AUTOMAT's news: its surprise this many sd above its usual
    news_gap: int = 200
    partner_news_z: float = 3.0  # the partner's: its own surprise (KL between its answers)
    listen_window: int = 50  # steps a heard symbol stays in its context
    notes: int = 8  # what the partner keeps, chosen by AUTOMAT's surprise


class Symbols:
    """Exact symbols for the screen's 8x8 blocks: a new id the first time a block is seen."""

    def __init__(self) -> None:
        self.ids: dict[int, int] = {}
        self._w = np.random.default_rng(1729).integers(1, 2**63, size=64, dtype=np.uint64)

    def grid(self, frame: np.ndarray) -> np.ndarray:
        g = np.ascontiguousarray(frame[..., 0]) if frame.ndim == 3 else frame
        blocks = g[: ROWS * CELL, : COLS * CELL].reshape(ROWS, CELL, COLS, CELL)
        blocks = blocks.transpose(0, 2, 1, 3).reshape(ROWS * COLS, CELL * CELL).astype(np.uint64)
        with np.errstate(over="ignore"):
            keys = (blocks * self._w).sum(axis=1)
        out = np.empty(ROWS * COLS, dtype=np.int64)
        for k, key in enumerate(keys.tolist()):
            self.ids.setdefault(key, len(self.ids))
            out[k] = key & 0x7FFF_FFFF_FFFF_FFFF  # the block's own hash: the same in any process
        return out.reshape(ROWS, COLS)


CONTEXT_BYTES = 400  # a context's dict entry, its Node and its counts, roughly (CPython)


def _rss_mb() -> float:
    """This process's resident memory in MB (Linux), or 0 when it cannot be read."""
    try:
        import os

        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        return 0.0


class Concentration:
    """The Dirichlet-process concentration, learned by empirical Bayes rather than picked.

    Each time a context seen n times before gets an outcome, it is new with probability
    alpha / (n + alpha). The maximum-likelihood alpha solves alpha = novel / sum 1/(n + alpha),
    found by a few fixed-point steps on a histogram of n. A world whose moves are deterministic
    drives alpha down, so a context seen once has little left to teach and untried ones lead.
    """

    BINS = 4096

    def __init__(self, alpha: float) -> None:
        self.alpha, self.version = alpha, 0
        self.novel = 0
        self.hist = np.zeros(self.BINS)

    def saw(self, n: int, novel: bool) -> None:
        if n >= 1:
            self.hist[min(n, self.BINS - 1)] += 1
            self.novel += int(novel)

    def refit(self) -> None:
        if self.hist.sum() < 50:
            return
        ns = np.arange(self.BINS)
        a = self.alpha
        for _ in range(20):
            a = max(1e-4, (self.novel + 0.5) / float((self.hist / (ns + a)).sum()))
        if abs(a - self.alpha) > 1e-3 * self.alpha:
            self.alpha, self.version = a, self.version + 1


class Node:
    """Counts of what followed one context, and its Dirichlet-process prediction."""

    __slots__ = ("counts", "n", "gain", "gain_n", "gain_v", "best")

    def __init__(self) -> None:
        self.counts: dict[int, int] = {}
        self.n = 0
        # its expected gain and likeliest outcome, cached until its counts change (the shared
        # base drifts too, but slowly: it is refreshed with the node's next count)
        self.gain, self.gain_n, self.gain_v, self.best = 0.0, -1, -1, -1

    def p(self, y: int, base: float, alpha: float) -> float:
        return (self.counts.get(y, 0) + alpha * base) / (self.n + alpha)

    def add(self, y: int) -> None:
        self.counts[y] = self.counts.get(y, 0) + 1
        self.n += 1


class Predictor:
    """The mixture of context experts over every cell of the next screen."""

    def __init__(self, cfg: FirstConfig) -> None:
        self.cfg = cfg
        self.nodes: list[dict[tuple[int, ...], Node]] = [defaultdict(Node) for _ in EXPERTS]
        self.base = Node()  # the shared base: how often each symbol appears at all
        self.logw = np.zeros((len(BUTTONS), len(EXPERTS)))  # log posterior per press
        self.last_bits = np.zeros(len(EXPERTS))
        self.conc = Concentration(cfg.alpha)
        self._steps = 0
        self.pruned = 0
        self.price_fn: Any = lambda: 1  # the price it keeps moves at: the cells' (set by the agent)
        self.price = 1  # keep a context only if it has been used more than this
        self.per_item = float("inf")  # bytes one held item costs, measured
        self.extra_held: Any = lambda: 0  # other items held under the same budget (map moves)
        # counts added since the last exchange, when it shares a memory with other bodies
        self.track = False
        self.delta: list[dict[tuple[int, ...], dict[int, int]]] = [{} for _ in EXPERTS]
        self.base_delta: dict[int, int] = {}

    def _pad(self, grid: np.ndarray) -> np.ndarray:
        return np.pad(grid, PAD, constant_values=-1)

    def _keys(self, padded: np.ndarray, a: int, e: int, msg: int = -1) -> list[tuple[int, ...]]:
        offs = EXPERTS[e]
        if not offs:
            return [(a,)] * (ROWS * COLS)
        views = [
            [msg] * (ROWS * COLS)
            if (dr, dc) == MSG
            else padded[PAD + dr : PAD + dr + ROWS, PAD + dc : PAD + dc + COLS].ravel().tolist()
            for dr, dc in offs
        ]
        return [(a, *vals) for vals in zip(*views, strict=True)]

    def _base_p(self, y: int) -> float:
        return (self.base.counts.get(y, 0) + 1.0) / (self.base.n + len(self.base.counts) + 1.0)

    def weights(self, a: int) -> np.ndarray:
        w = np.exp(self.logw[a] - self.logw[a].max())
        return w / w.sum()

    def learn(
        self, grid: np.ndarray, a: int, nxt: np.ndarray, msg: int = -1
    ) -> tuple[float, float]:
        """Observe one step. Returns (surprise in bits, information gain in bits)."""
        cfg, padded, ys = self.cfg, self._pad(grid), nxt.ravel().tolist()
        al = self.conc.alpha
        w = self.weights(a)
        before = np.zeros((len(EXPERTS), len(ys)))
        keys = [self._keys(padded, a, e, msg) for e in range(len(EXPERTS))]
        bases = [self._base_p(y) for y in ys]
        for e in range(len(EXPERTS)):
            nodes = self.nodes[e]
            before[e] = [
                nodes[k].p(y, b, al) if k in nodes else b
                for k, y, b in zip(keys[e], ys, bases, strict=True)
            ]
        mix = w @ before
        surprise = float(-np.log2(mix).sum())
        for y in ys:
            self.base.add(y)
        best_e = int(np.argmax(self.logw[a]))
        for e in range(len(EXPERTS)):
            nodes = self.nodes[e]
            for k, y in zip(keys[e], ys, strict=True):
                node = nodes[k]
                if e == best_e:
                    self.conc.saw(node.n, y not in node.counts)
                node.add(y)
        if self.track:
            for y in ys:
                self.base_delta[y] = self.base_delta.get(y, 0) + 1
            for e in range(len(EXPERTS)):
                de = self.delta[e]
                for k, y in zip(keys[e], ys, strict=True):
                    d = de.get(k)
                    if d is None:
                        de[k] = {y: 1}
                    else:
                        d[y] = d.get(y, 0) + 1
        self._steps += 1
        if self._steps % 100 == 0:
            self.conc.refit()
        if self.cfg.prune_every and self._steps % self.cfg.prune_every == 0:
            self.prune()
        bases = [self._base_p(y) for y in ys]
        after = np.zeros_like(before)
        for e in range(len(EXPERTS)):
            nodes = self.nodes[e]
            after[e] = [nodes[k].p(y, b, al) for k, y, b in zip(keys[e], ys, bases, strict=True)]
        gain = float(np.log2(w @ after).sum() - np.log2(mix).sum())
        self.last_bits = -np.log2(before).sum(axis=1)  # each expert's code length for this screen
        # evidence: each expert's code length on this screen, then a fixed-share step
        lw = self.logw[a] + np.log(before).sum(axis=1)
        lw -= lw.max()
        p = np.exp(lw)
        p /= p.sum()
        p = (1 - cfg.share) * p + cfg.share / len(EXPERTS)
        self.logw[a] = np.log(p)
        return surprise, max(0.0, gain)

    def take_delta(self) -> dict[str, Any]:
        out = {"cells": self.delta, "base": self.base_delta}
        self.delta, self.base_delta = [{} for _ in EXPERTS], {}
        return out

    def absorb(self, delta: dict[str, Any]) -> None:
        """Add another body's counts: counts are sufficient statistics, so they simply add."""
        for y, c in delta["base"].items():
            self.base.counts[y] = self.base.counts.get(y, 0) + c
            self.base.n += c
        for e, de in enumerate(delta["cells"]):
            nodes = self.nodes[e]
            for k, ys in de.items():
                node = nodes.get(k)
                if node is None:
                    if self.cfg.memory_mb and sum(ys.values()) <= self.price:
                        continue  # on a budget, new here and not used past the price: dropped
                    node = nodes[k]
                for y, c in ys.items():
                    node.counts[y] = node.counts.get(y, 0) + c
                    node.n += c

    def prune(self) -> int:
        """Keep what pays. A context is kept while its uses beat its upkeep: n > price. A context
        seen once has never saved a bit (its first outcome cannot be predicted from it), so the
        price starts at 1. With a memory budget the price is set by memory itself: it rises
        while the process is over budget and falls when there is room (nucleation's
        n * saved > upkeep, with the upkeep priced by scarcity; UNIFIED 37, Landauer 40)."""
        budget = self.cfg.memory_mb
        if budget:
            # Priced by what it holds, with the cost of one held item measured, not assumed:
            # process size over items held, the lowest seen. Process size alone would push the
            # price up for ever (freed memory is rarely handed back, so after a prune the ratio
            # rises with nothing new held); counting alone needs to know what an item costs.
            held = sum(len(n) for n in self.nodes) + self.extra_held()
            mb = _rss_mb()
            if held and mb:
                self.per_item = min(self.per_item, mb * 1e6 / held)
            per = self.per_item if self.per_item < float("inf") else CONTEXT_BYTES
            room = budget * 1e6 / per
            if held > room:
                self.price += 1
            elif held < 0.8 * room and self.price > 1:
                self.price -= 1
        dropped = 0
        for nodes in self.nodes:
            dead = [k for k, node in nodes.items() if node.n <= self.price]
            for k in dead:
                del nodes[k]
            dropped += len(dead)
        self.pruned += dropped
        return dropped

    def expected_gain(self, grid: np.ndarray, a: int, msg: int = -1) -> tuple[float, np.ndarray]:
        """Expected information gain of pressing `a` on this screen, and the likeliest next one.

        Closed form per cell from the best expert's counts: for each outcome y it could see,
        the gain is log p_after(y) - log p_before(y), weighted by p_before(y); the outcomes it
        has never seen there are lumped together at the base rate.
        """
        padded = self._pad(grid)
        e = int(np.argmax(self.logw[a]))
        nodes, keys = self.nodes[e], self._keys(padded, a, e, msg)
        unseen_b = 1.0 / (len(self.base.counts) + 1.0)
        al, ver = self.conc.alpha, self.conc.version
        fresh = math.log2((1 + al * unseen_b) / ((1 + al) * unseen_b))
        total, guess = 0.0, grid.ravel().copy()
        for k_i, k in enumerate(keys):
            node = nodes.get(k)
            if node is None or node.n == 0:
                total += fresh  # a context never seen: what its first outcome would teach
                continue
            if node.gain_n != node.n or node.gain_v != ver:
                node.gain = _gain_of(node, al, unseen_b, self._base_p)
                node.best = max(node.counts.items(), key=lambda kv: kv[1])[0]
                node.gain_n, node.gain_v = node.n, ver
            total += node.gain
            guess[k_i] = node.best
        return total, guess.reshape(grid.shape)


def _gain_of(node: Node | None, alpha: float, unseen_b: float, base) -> float:
    """Expected information gain, in bits, of one more outcome in this context."""
    if node is None or node.n == 0:
        return math.log2((1 + alpha * unseen_b) / ((1 + alpha) * unseen_b))
    n, total, seen_mass = node.n, 0.0, 0.0
    for y, c in node.counts.items():
        b = base(y)
        pb = (c + alpha * b) / (n + alpha)
        pa = (c + 1 + alpha * b) / (n + 1 + alpha)
        total += pb * math.log2(pa / pb)
        seen_mass += pb
    rest = max(0.0, 1.0 - seen_mass)
    if rest > 0:
        pb = alpha * unseen_b / (n + alpha)
        pa = (1 + alpha * unseen_b) / (n + 1 + alpha)
        total += rest * math.log2(pa / pb)
    return total


class Places:
    """Whole screens as symbols, and the map between them: (screen, press) -> next screen."""

    def __init__(self, cfg: FirstConfig) -> None:
        self.cfg = cfg
        self.ids: dict[int, int] = {}  # a screen's hash -> its id (the hash, not its 2.9 kB)
        self.trans: dict[tuple[int, int], Node] = {}
        self.conc = Concentration(cfg.alpha)
        self.visits: dict[int, int] = {}
        self._steps = 0
        self.track = False
        self.delta: dict[tuple[int, int], dict[int, int]] = {}
        self.pruned = 0
        self.price_fn: Any = lambda: 1  # the price it keeps moves at: the cells' (set by the agent)

    def id(self, grid: np.ndarray) -> int:
        """A screen's id is its content hash, the same in every process (bodies share a map)."""
        import hashlib

        h = int.from_bytes(hashlib.blake2b(grid.tobytes(), digest_size=8).digest(), "little")
        self.ids.setdefault(h, len(self.ids))
        return h

    def learn(self, s: int, a: int, t: int) -> float:
        """Count one move; returns its information gain in bits (code length saved on it)."""
        node = self.trans.setdefault((s, a), Node())
        self.conc.saw(node.n, t not in node.counts)
        al, b = self.conc.alpha, 1.0 / (len(self.ids) + 1.0)
        before = node.p(t, b, al)
        node.add(t)
        gain = math.log2(node.p(t, b, al) / before)
        self.visits[t] = self.visits.get(t, 0) + 1
        if self.cfg.prune_every and self._steps % self.cfg.prune_every == 0 and self._steps:
            self.pruned += self.prune()
        if self.track:
            d = self.delta.setdefault((s, a), {})
            d[t] = d.get(t, 0) + 1
        self._steps += 1
        if self._steps % 100 == 0:
            self.conc.refit()
        return max(0.0, gain)

    def take_delta(self) -> dict[tuple[int, int], dict[int, int]]:
        out, self.delta = self.delta, {}
        return out

    def absorb(self, delta: dict[tuple[int, int], dict[int, int]]) -> None:
        for key, ts in delta.items():
            node = self.trans.setdefault(key, Node())
            for t, c in ts.items():
                node.counts[t] = node.counts.get(t, 0) + c
                node.n += c
                self.ids.setdefault(t, len(self.ids))
                self.visits[t] = self.visits.get(t, 0) + c
            self.ids.setdefault(key[0], len(self.ids))

    def prune(self) -> int:
        """A move seen once has not been reused, so it has saved nothing yet: dropped, like the
        cells' contexts at price 1. Its screen stays known (the screen count is the prior)."""
        price = self.price_fn()
        dead = [k for k, node in self.trans.items() if node.n <= price]
        for k in dead:
            del self.trans[k]
        return len(dead)

    def gain(self, s: int, a: int) -> float:
        b = 1.0 / (len(self.ids) + 1.0)
        return _gain_of(self.trans.get((s, a)), self.conc.alpha, b, lambda _y: b)

    def plan(self, s: int, reach: int) -> tuple[np.ndarray, list[int]]:
        """Per first press: the best discounted gain reachable along the likeliest moves, and
        the path to the best of all. Breadth-first, each screen expanded once."""
        cfg = self.cfg
        best = np.zeros(len(BUTTONS))
        top, top_path = -1.0, [0]
        seen = {s}
        frontier: list[tuple[int, list[int]]] = [(s, [])]
        disc = 1.0
        for _ in range(reach):
            nxt: list[tuple[int, list[int]]] = []
            for node_s, path in frontier:
                for a in range(len(BUTTONS)):
                    first = path[0] if path else a
                    v = disc * self.gain(node_s, a)
                    if v > best[first]:
                        best[first] = v
                    if v > top:
                        top, top_path = v, [*path, a]
                    node = self.trans.get((node_s, a))
                    if node is None or node.n == 0:
                        continue
                    t = max(node.counts.items(), key=lambda kv: kv[1])[0]
                    if t not in seen:
                        seen.add(t)
                        nxt.append((t, [*path, a]))
            if not nxt:
                break
            frontier, disc = nxt, disc * cfg.discount
        return best, top_path


class FirstAgent:
    def __init__(self, cfg: FirstConfig, body: int = 0) -> None:
        self.cfg = cfg
        self.body = body  # in a hive, which body: it only rotates the order ties are broken in
        self.pressed = np.zeros(len(BUTTONS), dtype=np.int64)  # presses made, for tie-breaks
        self.pred = Predictor(cfg)
        self.places = Places(cfg)
        # one budget, one price: the map's moves are held under the same upkeep as the contexts
        self.pred.extra_held = lambda: len(self.places.trans)
        self.places.price_fn = lambda: self.pred.price
        self.fun_s = 0.0  # smoothed realized information gain
        self.fun_long = 0.0
        self.pressure = 0
        self.last_learn = 0
        self.gaps: list[int] = []  # steps between learning events: theta comes from these
        self.flips = 0
        self.plan: list[int] = []
        self.step = 0
        self.surprise: list[float] = []
        self.fun: list[float] = []
        # what it hears, and what each symbol has been worth to press after (keep what pays)
        self.msg, self.msg_left = -1, 0
        # The noisy-TV guard. Expected gain is a forecast from counts; where aliasing (a cursor
        # it cannot see, a random draw) keeps outcomes new, the forecast stays high while
        # nothing is learned. So each press's forecast is trusted only as far as that press
        # has recently paid what was forecast (realized / forecast gain, capped at 1): the trust
        # gate applied to its own predictions.
        self.paid_r = np.zeros(len(BUTTONS))
        self.paid_e = np.zeros(len(BUTTONS))
        self._forecast: np.ndarray | None = None
        self.sym_q: dict[tuple[int, int], tuple[float, int]] = {}
        self.own_gain, self.own_n = 0.0, 0
        self.msg_bits: list[float] = []  # bits the message context saved, per step heard
        self.cry = self.news = False
        self._sz_m, self._sz_v, self._news_at = 0.0, 1.0, -(10**9)

    def hear(self, sym: int) -> None:
        self.msg, self.msg_left = sym, self.cfg.listen_window

    def _from_message(self) -> np.ndarray:
        """Per press: what pressing it while hearing this symbol has paid above its own usual,
        and only what pays (the gate: max(0, value))."""
        out = np.zeros(len(BUTTONS))
        if self.msg < 0 or self.own_n == 0:
            return out
        base = self.own_gain / self.own_n
        for a in range(len(BUTTONS)):
            tot, n = self.sym_q.get((self.msg, a), (0.0, 0))
            out[a] = max(0.0, (tot + base) / (n + 1) - base)  # one prior pull to its usual
        return out

    def _score(self, grid: np.ndarray, depth: int) -> np.ndarray:
        cfg = self.cfg
        out = np.zeros(len(BUTTONS))
        for a in range(len(BUTTONS)):
            g, nxt = self.pred.expected_gain(grid, a, self.msg)
            if depth > 1:
                g += cfg.discount * float(self._score(nxt, depth - 1).max())
            out[a] = g
        return out

    def act(self, grid: np.ndarray) -> int:
        here = self.places.id(grid)
        if self.plan:
            return self.plan.pop(0)
        theta = 2 * float(np.median(self.gaps)) if len(self.gaps) >= 5 else 100.0
        if self.pressure >= theta:  # the flip: search the whole map for the biggest gap
            self.pressure, self.flips, self.cry = 0, self.flips + 1, True
            _, path = self.places.plan(here, self.cfg.flip_reach)
            self.plan = path
            return self.plan.pop(0)
        far, _ = self.places.plan(here, self.cfg.reach)
        forecast = self._score(grid, self.cfg.horizon) + far
        # the forecast, checked against what each press has actually paid (spot checks)
        trust = (self.paid_r + 1.0) / (self.paid_e + 1.0)
        s = np.minimum(1.0, trust) * forecast + self._from_message()
        self._forecast = forecast
        # No dice. Presses whose scores sit within the spread of its own scores are ones it cannot
        # tell apart; among those it takes the one it has tried least on this screen (the most
        # prior uncertainty left), then least overall, then the first. Deterministic: the same
        # history gives the same press.
        spread = float(s.std())
        close = np.flatnonzero(s >= s.max() - spread)
        tried = [self.places.trans.get((here, int(a))) for a in close]
        n_b = len(BUTTONS)
        key = [
            (0 if node is None else node.n, int(self.pressed[a]), (int(a) + self.body) % n_b)
            for a, node in zip(close, tried, strict=True)
        ]
        a = (min(key)[2] - self.body) % len(BUTTONS)
        self.pressed[a] += 1
        return a

    def feel(self, grid: np.ndarray, a: int, nxt: np.ndarray) -> None:
        cfg = self.cfg
        surprise, gain = self.pred.learn(grid, a, nxt, self.msg)
        gain += self.places.learn(self.places.id(grid), a, self.places.id(nxt))
        if self._forecast is not None:
            r = cfg.paid_rate
            self.paid_r[a] += r * (gain - self.paid_r[a])
            self.paid_e[a] += r * (float(self._forecast[a]) - self.paid_e[a])
            self._forecast = None
        if self.msg >= 0:
            bits = self.pred.last_bits
            self.msg_bits.append(float(bits[1] - bits[-1]))  # the cell alone, minus with message
            tot, n = self.sym_q.get((self.msg, a), (0.0, 0))
            self.sym_q[(self.msg, a)] = (tot + gain, n + 1)
            self.msg_left -= 1
            if self.msg_left <= 0:
                self.msg = -1
        else:
            self.own_gain, self.own_n = self.own_gain + gain, self.own_n + 1
        d = surprise - self._sz_m  # news: surprise far above its own usual
        z = d / math.sqrt(self._sz_v + 1e-12)
        self._sz_m += 0.01 * d
        self._sz_v += 0.01 * (d * d - self._sz_v)
        if self.step > 50 and z > cfg.news_z and self.step - self._news_at > cfg.news_gap:
            self.news, self._news_at = True, self.step
        self.surprise.append(surprise)
        self.fun.append(gain)
        self.fun_s += (gain - self.fun_s) / cfg.fun_window
        span = max(1, min(self.step + 1, 20 * cfg.fun_window))
        self.fun_long += (self.fun_s - self.fun_long) / span
        eps = cfg.eps_frac * self.fun_long
        if self.fun_s > eps:  # real learning: pressure resets (anti-windup)
            if self.pressure > 0:
                self.gaps.append(self.step - self.last_learn)
                del self.gaps[:-200]
            self.last_learn, self.pressure = self.step, 0
        else:
            self.pressure += 1
        self.step += 1


def _partner_loop(name: str, cfg: FirstConfig, req: Any, res: Any) -> None:
    """The GPU side, in its own process: one answer per request, its own surprise and notes."""
    from automat.game.partner import VOCAB, Channel, make_partner

    partner = make_partner(name, cfg.seed)
    channel = Channel(cfg.seed)
    notes: list[str] = []
    prev: np.ndarray | None = None
    kz, cz = [0.0, 1.0, 0], [0.0, 1.0, 0]
    res.put({"ready": True})
    while True:
        job = req.get()
        if job is None:
            break
        frames, step, up = job
        t0 = time.time()
        if up["news"]:
            note = partner.read(frames).strip()
            if note and note.lower().rstrip(".") != "none":
                notes = [*notes, note[:160]][-cfg.notes :]
        p = np.asarray(partner.choose(frames, notes), dtype=float)
        p = p / p.sum()
        kl = None
        if prev is not None:
            kl = float((p * np.log2((p + 1e-12) / (prev + 1e-12))).sum())
        prev = p
        conf = 1 - float(-(p * np.log2(p + 1e-12)).sum()) / math.log2(len(VOCAB))
        k = Link._z(kz, kl) if kl is not None else 0.0
        c = Link._z(cz, conf)
        reason = "answer" if up["cry"] and c > 0 else "news" if k > cfg.partner_news_z else None
        said = None
        if reason:
            word = VOCAB[int(np.argmax(p))]
            said = {"reason": reason, "word": word, "symbol": channel.symbol[word], "step": step}
        res.put(
            {
                "row": {"step": step, "kl": kl, "conf": round(conf, 4), "up": up, "said": said},
                "said": said,
                "seconds": time.time() - t0,
                "notes": notes,
            }
        )


class Link:
    """The channel between the CPU (AUTOMAT, counting) and the GPU (the partner's weights).

    The partner runs in its own process (a thread would share Python's interpreter lock with the
    counting loop and starve), always on the latest screen, as fast as it can. Up: AUTOMAT cries
    on a flip and sends news on a surprise spike; at news the partner reads the screen and keeps
    it as a note (AUTOMAT's surprise chooses its memory). Down: the partner speaks when its own
    surprise spikes (how far its answer moved, in bits), or answers a cry when it is surer than
    its usual. What crosses is a bare symbol from a shuffled codebook.
    """

    def __init__(self, name: str, cfg: FirstConfig) -> None:
        import multiprocessing as mp

        from automat.game.partner import Channel

        ctx = mp.get_context("fork")  # the parent never touches the GPU; the child loads it
        self.cfg = cfg
        self.channel = Channel(cfg.seed)
        self.req, self.res = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_partner_loop, args=(name, cfg, self.req, self.res))
        self.proc.daemon = True
        self.proc.start()
        self.busy = True  # until it says it is loaded
        self.up = {"cry": False, "news": False}
        self.notes: list[str] = []
        self.log: list[dict[str, Any]] = []
        self.looks, self.seconds = 0, 0.0
        self._inbox: list[dict[str, Any]] = []

    @staticmethod
    def _z(st: list[float], x: float) -> float:
        if st[2] == 0:
            st[0], st[1], st[2] = x, max(x * x, 1e-6), 1
            return 0.0
        d = x - st[0]
        z = d / math.sqrt(st[1] + 1e-12)
        st[0] += 0.05 * d
        st[1] += 0.05 * (d * d - st[1])
        st[2] += 1
        return z

    def _drain(self) -> None:
        import queue

        while True:
            try:
                r = self.res.get_nowait()
            except queue.Empty:
                return
            self.busy = False
            if "row" not in r:
                continue
            self.looks += 1
            self.seconds += r["seconds"]
            self.notes = r["notes"]
            if len(self.log) < 200000:
                self.log.append(r["row"])
            if r["said"]:
                self._inbox.append(r["said"])

    def post(self, frames: list[np.ndarray], step: int, cry: bool, news: bool) -> None:
        self.up["cry"] |= cry
        self.up["news"] |= news
        self._drain()
        if not self.busy:
            self.req.put(([np.asarray(f) for f in frames], step, dict(self.up)))
            self.busy, self.up = True, {"cry": False, "news": False}

    def take(self) -> list[dict[str, Any]]:
        self._drain()
        out, self._inbox = self._inbox, []
        return out

    def close(self) -> None:
        self.req.put(None)
        deadline = time.time() + 60
        while self.proc.is_alive() and time.time() < deadline:
            self._drain()
            time.sleep(0.05)
        self._drain()
        if self.proc.is_alive():
            self.proc.terminate()


def _snapshot(frame: np.ndarray, path: Path) -> None:
    try:
        from PIL import Image

        Image.fromarray(np.asarray(frame)[..., :3].astype(np.uint8)).save(path)
    except Exception:  # a picture is only for looking at; never stop the run for it
        pass


def _blocks(xs: list[float], n: int) -> list[float]:
    return [round(float(np.mean(xs[i : i + n])), 4) for i in range(0, len(xs), n)]


def first_journey(
    cfg: FirstConfig,
    body: int = 0,
    exchange: Any = None,
) -> dict[str, Any]:
    """One run from power-on. The RAM is read only for the score, never shown to the agent.

    In a hive (hive.py) this is one body: every `sync_every` steps `exchange(agent, progress)`
    trades counts with the other bodies and returns True when the hive is done."""
    from automat.game.emulator import Game
    from automat.game.record import IntroLatch

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    game = Game(cfg.rom, fresh=True)
    intro, intro_done = IntroLatch(), None
    agent, symbols = FirstAgent(cfg, body=body), Symbols()
    if exchange is not None:
        agent.pred.track = agent.places.track = True
    first: dict[int, int] = {}
    tiles: set[tuple[int, int, int]] = set()
    badges_at: dict[str, int] = {}
    ended_by, reached = "steps", None
    t0 = time.time()
    frame = game.screen()
    grid = symbols.grid(frame)
    link = None
    if cfg.partner:
        link = Link(cfg.partner, cfg)
    heard: list[dict[str, Any]] = []
    presses = np.zeros(len(BUTTONS), dtype=int)

    def progress(i: int) -> dict[str, Any]:
        return {
            "step": i,
            "seconds": round(time.time() - t0, 1),
            "badges": badges_at,
            "maps": {map_name(m): t for m, t in sorted(first.items(), key=lambda kv: kv[1])},
            "tiles_true": len(tiles),
            "symbols": len(symbols.ids),
            "contexts": sum(len(n) for n in agent.pred.nodes),
            "contexts_pruned": agent.pred.pruned,
            "upkeep_price": agent.pred.price,
            "bytes_per_item": None
            if agent.pred.per_item == float("inf")
            else round(agent.pred.per_item),
            "rss_mb": round(_rss_mb(), 1),
            "moves_held": len(agent.places.trans),
            "moves_pruned": agent.places.pruned,
            "screens": len(agent.places.ids),
            "flips": agent.flips,
            "fun_smoothed": round(agent.fun_s, 4),
            "alpha_cells": round(agent.pred.conc.alpha, 5),
            "alpha_screens": round(agent.places.conc.alpha, 5),
            "presses_since_last": {BUTTONS[k]: int(v) for k, v in enumerate(presses)},
            "most_visited_screens": sorted(agent.places.visits.values(), reverse=True)[:10],
            "channel_so_far": None
            if link is None
            else {
                "looks": link.looks,
                "heard": len(heard),
                "message_bits_saved_mean": round(float(np.mean(agent.msg_bits)), 4)
                if agent.msg_bits
                else None,
                "message_expert_weight": [
                    round(float(agent.pred.weights(a)[-1]), 3) for a in range(len(BUTTONS))
                ],
                "notes": link.notes[-3:],
            },
        }

    i = -1
    while cfg.steps <= 0 or i + 1 < cfg.steps:
        i += 1
        if link is not None:
            link.post([frame], i, agent.cry, agent.news)
            agent.cry = agent.news = False
            for m in link.take():
                agent.hear(m["symbol"])
                heard.append({**m, "heard_at": i})
        a = agent.act(grid)
        presses[a] += 1
        s = intro(game.act(BUTTONS[a]))
        frame = game.screen()
        nxt = symbols.grid(frame)
        agent.feel(grid, a, nxt)
        grid = nxt
        if s.started:
            if intro_done is None:
                intro_done = i
            first.setdefault(s.map_id, i)
            tiles.add((s.map_id, s.x, s.y))
            for n, name in enumerate(BADGE_NAMES):
                if s.badges & (1 << n):
                    badges_at.setdefault(name, i)
            if cfg.until == "map" and s.map_id == cfg.goal_map:
                reached, ended_by = i, "goal_map"
                break
            if cfg.until == "gym" and (s.badges or s.map_id == HALL_OF_FAME):
                reached, ended_by = i, "badge" if s.badges else "hall_of_fame"
                break
        if i % cfg.progress_every == 0:
            (out / "progress.json").write_text(json.dumps(progress(i), indent=1))
            presses[:] = 0
            _snapshot(frame, out / "now.png")  # what it is looking at: stays on this machine
        if exchange is not None and (i + 1) % cfg.sync_every == 0 and exchange(agent, progress(i)):
            ended_by = "hive"
            break
    game.close()
    if link is not None:
        link.close()
        with (out / "partner_looks.jsonl").open("w") as f:
            for row in link.log:
                f.write(json.dumps(row) + "\n")
    mb = agent.msg_bits
    summary = {
        "config": asdict(cfg),
        **progress(i),
        "ended_by": ended_by,
        "reached_goal_at_step": reached,
        "intro_done_at_step": intro_done,
        "first_entry": {str(m): t for m, t in first.items()},
        "expert_weights": {
            BUTTONS[a]: [round(float(x), 3) for x in agent.pred.weights(a)]
            for a in range(len(BUTTONS))
        },
        "surprise_bits_by_2000_steps": _blocks(agent.surprise, 2000),
        "fun_bits_by_2000_steps": _blocks(agent.fun, 2000),
        "learning_gap_median": float(np.median(agent.gaps)) if agent.gaps else None,
        "channel": None
        if link is None
        else {
            "partner": cfg.partner,
            "looks": link.looks,
            "gpu_seconds": round(link.seconds, 1),
            "heard": len(heard),
            "heard_by_reason": {
                r: sum(1 for m in heard if m["reason"] == r) for r in ("answer", "news")
            },
            "lag_steps_median": float(np.median([m["heard_at"] - m["step"] for m in heard]))
            if heard
            else None,
            "notes": link.notes,
            "codebook": link.channel.symbol,
            # grounding by compression: bits per step the message context saved over the cell
            # alone, while a symbol was being heard; above zero, the symbol means something
            "message_bits_saved_mean": round(float(np.mean(mb)), 4) if mb else None,
            "message_bits_saved_by_10000": [
                round(float(np.mean(mb[k : k + 10000])), 4) for k in range(0, len(mb), 10000)
            ],
            "message_expert_weight": {
                BUTTONS[a]: round(float(agent.pred.weights(a)[-1]), 4) for a in range(len(BUTTONS))
            },
            "pays_after_symbol": {
                f"{sym}:{BUTTONS[a]}": [round(t / n, 3), n]
                for (sym, a), (t, n) in agent.sym_q.items()
            },
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
