"""The trust gate over traders: who to listen to, who to probe, and why.

Every trader is a partner whose claims (their net position at decision time) are checked when the
market resolves. The gate keeps the ones whose checked bits beat a floor, spends a fixed share of
its attention on probing others so it can't freeze on a first impression (the dark room), and
finds whom to probe with a personalised PageRank over "who traded the same way first".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from automat.markets.data import Market


@dataclass
class GateConfig:
    capacity: int = 300  # how many traders the router follows at once (its attention)
    explore: float = 0.2  # share of capacity always spent probing (0 = the dark room)
    pagerank_share: float = 0.5  # of probes, the share picked by PageRank (rest at random)
    z: float = 1.0  # keep while mean - z * stderr > floor
    floor_bits: float = 0.0
    prior_n: float = 5.0  # shrink each mean toward 0 by this many pseudo-markets
    min_n: int = 3
    hear_all: bool = False  # ablation: every trader is heard, no attention limit
    seed: int = 0


@dataclass
class Row:
    """One trader's ledger row. A dropped trader keeps its row (never delete structure)."""

    n: int = 0
    hits: int = 0  # claims on the winning side
    bits: float = 0.0
    sq: float = 0.0
    status: str = "unseen"  # unseen | probing | kept | dropped
    why: str = ""

    def mean(self) -> float:
        return self.bits / self.n if self.n else 0.0

    def lcb(self, z: float) -> float:
        if self.n < 2:
            return -math.inf
        m = self.mean()
        var = max(self.sq / self.n - m * m, 1e-6)
        return m - z * math.sqrt(var / self.n)

    def weight(self, prior_n: float) -> float:
        return self.bits / (self.n + prior_n)


@dataclass
class Event:
    t_ms: int
    user: str
    action: str
    why: str


class TrustGate:
    def __init__(self, cfg: GateConfig) -> None:
        self.cfg = cfg
        self.rows: dict[str, Row] = {}
        self.follow: set[str] = set()
        self.events: list[Event] = []
        self.rng = random.Random(cfg.seed)
        self.seen_users: list[str] = []  # everyone seen trading (public, outcome-free)
        self._seen: set[str] = set()
        self.edges: dict[tuple[str, str], float] = {}  # (follower, leader) -> weight
        self.pending: list[tuple[Market, set[str]]] = []  # decided, not yet resolved
        self._planned = False

    # --- what the router may see at time t -------------------------------------------------
    def observe_public(self, m: Market) -> None:
        """Bets before the decision time are public: grow the who-led-whom graph (no outcomes)."""
        for i, c in enumerate(m.claims):
            if c.user not in self._seen:
                self._seen.add(c.user)
                self.seen_users.append(c.user)
            # c endorses earlier traders who took the same side (they led, c followed)
            for e in m.claims[max(0, i - 30) : i]:
                if e.side == c.side and e.user != c.user:
                    k = (c.user, e.user)
                    self.edges[k] = self.edges.get(k, 0.0) + 1.0

    def settle(self, now_ms: int) -> None:
        """Markets that resolved before `now` reveal whether heard claims checked out."""
        still = []
        for m, heard in self.pending:
            if m.resolve_ms >= now_ms:
                still.append((m, heard))
                continue
            for c in m.claims:
                if c.user not in heard:
                    continue
                r = self.rows.setdefault(c.user, Row())
                r.n += 1
                r.hits += int((c.side > 0) == bool(m.yes))
                r.bits += c.bits
                r.sq += c.bits * c.bits
        self.pending = still

    # --- deciding whom to follow ------------------------------------------------------------
    def pagerank(
        self, seeds: dict[str, float], alpha: float = 0.85, iters: int = 30
    ) -> dict[str, float]:
        if not self.edges or not seeds:
            return {}
        idx = {u: i for i, u in enumerate(self.seen_users)}
        rows, cols, vals = [], [], []
        for (a, b), w in self.edges.items():
            # trust flows from a trusted follower to the leader it followed
            rows.append(idx[b])
            cols.append(idx[a])
            vals.append(w)
        n = len(idx)
        M = sparse.csc_matrix((vals, (rows, cols)), shape=(n, n))
        out = np.asarray(M.sum(axis=0)).ravel()
        out[out == 0] = 1.0
        M = M.multiply(1.0 / out).tocsr()
        s = np.zeros(n)
        for u, w in seeds.items():
            if u in idx:
                s[idx[u]] = w
        if s.sum() <= 0:
            return {}
        s /= s.sum()
        r = s.copy()
        for _ in range(iters):
            r = (1 - alpha) * s + alpha * (M @ r)
        return {u: float(r[i]) for u, i in idx.items() if r[i] > 0}

    def replan(self, now_ms: int) -> None:
        cfg = self.cfg
        if cfg.hear_all:
            return
        kept, dropped = [], []
        for u, r in self.rows.items():
            if r.n >= cfg.min_n and r.lcb(cfg.z) > cfg.floor_bits:
                kept.append(u)
            elif r.n >= cfg.min_n:
                dropped.append(u)
        kept.sort(key=lambda u: self.rows[u].lcb(cfg.z), reverse=True)
        n_exploit = int(round(cfg.capacity * (1 - cfg.explore)))
        exploit = kept[:n_exploit]
        # probation: followed but not yet judged keep their seat until judged
        probation = [u for u in sorted(self.follow) if self.rows.get(u, Row()).n < cfg.min_n]
        n_probe = cfg.capacity - len(exploit)
        probes = probation[:n_probe]
        need = n_probe - len(probes)
        if cfg.explore == 0 and self._planned:
            need = 0  # the dark room: after the first look, never look at anyone new
        if need > 0:
            taken = set(exploit) | set(probes)
            ppr = self.pagerank({u: max(self.rows[u].weight(cfg.prior_n), 1e-9) for u in exploit})
            by_rank = [
                u
                for u, _ in sorted(ppr.items(), key=lambda kv: -kv[1])
                if u not in taken and u not in exploit
            ]
            pool = [u for u in self.seen_users if u not in taken]
            n_pr = int(round(need * cfg.pagerank_share)) if by_rank else 0
            picks = by_rank[:n_pr]
            rest = [u for u in pool if u not in set(picks)]
            # re-probing a dropped trader is allowed: a trader who got better can rejoin
            picks += self.rng.sample(rest, min(need - len(picks), len(rest)))
            for u in picks:
                how = "pagerank" if u in set(by_rank[:n_pr]) else "random"
                self._status(
                    now_ms,
                    u,
                    "probing",
                    f"probe ({how}): "
                    + ("re-probing a dropped trader" if u in dropped else "no record yet"),
                )
            probes += picks
        new = set(exploit) | set(probes)
        for u in exploit:
            r = self.rows[u]
            self._status(
                now_ms,
                u,
                "kept",
                f"kept: {r.n} checked markets, {r.mean():+.3f} bits each, "
                f"lower bound {r.lcb(cfg.z):+.3f} > floor {cfg.floor_bits:+.3f}, "
                f"{r.hits}/{r.n} on the winning side",
            )
        for u in sorted(self.follow - new):
            r = self.rows.get(u, Row())
            if r.n >= cfg.min_n and r.lcb(cfg.z) <= cfg.floor_bits:
                self._status(
                    now_ms,
                    u,
                    "dropped",
                    f"dropped: {r.n} checked markets, {r.mean():+.3f} bits each, "
                    f"lower bound {r.lcb(cfg.z):+.3f} <= floor",
                )
            else:
                self._status(
                    now_ms, u, "dropped", "dropped: lost seat to a better-evidenced trader"
                )
        self.follow = new
        if len(new) >= cfg.capacity:
            self._planned = True  # the dark room takes its one full look here

    def _status(self, t: int, u: str, status: str, why: str) -> None:
        r = self.rows.setdefault(u, Row())
        if r.status != status:
            self.events.append(Event(t, u, status, why))
        r.status, r.why = status, why

    # --- using it ---------------------------------------------------------------------------
    def signal(self, m: Market) -> tuple[float, set[str]]:
        """Trust-weighted net side of the traders we listen to. Returns (signal, who was heard)."""
        cfg = self.cfg
        heard = (
            {c.user for c in m.claims}
            if cfg.hear_all
            else {c.user for c in m.claims if c.user in self.follow}
        )
        s = 0.0
        for c in m.claims:
            if c.user not in heard:
                continue
            r = self.rows.get(c.user)
            if r is None or r.n < cfg.min_n:
                continue
            if cfg.hear_all or r.status == "kept":
                w = r.weight(cfg.prior_n)
                if cfg.hear_all and r.lcb(cfg.z) <= cfg.floor_bits:
                    continue
                s += w * c.side
        return s, heard

    def decide(self, m: Market) -> float:
        s, heard = self.signal(m)
        self.pending.append((m, heard))
        return s


def follow_all_signal(m: Market) -> float:
    """No gate: every trader holding a side counts the same."""
    return float(sum(c.side for c in m.claims)) / max(1, len(m.claims))


@dataclass
class Trace:
    ids: list[str] = field(default_factory=list)
    signal: list[float] = field(default_factory=list)


def walk_forward(
    markets: list[Market], cfg: GateConfig, replan_days: float = 7.0
) -> tuple[TrustGate, np.ndarray]:
    """Run the gate through markets in decision-time order, never peeking at unresolved outcomes."""
    gate = TrustGate(cfg)
    sig = np.zeros(len(markets))
    next_plan = 0
    for i, m in enumerate(markets):
        gate.settle(m.decide_ms)
        if m.decide_ms >= next_plan:
            gate.replan(m.decide_ms)
            next_plan = m.decide_ms + int(replan_days * 86400e3)
        sig[i] = gate.decide(m)
        gate.observe_public(m)
    return gate, sig
