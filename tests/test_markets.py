"""The trust gate on synthetic markets: it should find the skilled trader, never peek at
unresolved outcomes, and keep exploring unless told not to."""

from __future__ import annotations

import random

import numpy as np

from automat.markets.backtest import fit_beta, paper_trades
from automat.markets.data import Claim, Market, bits_added
from automat.markets.gate import GateConfig, TrustGate, walk_forward

DAY = 86400_000


def synthetic(n: int = 400, seed: int = 0) -> list[Market]:
    """Trader 'sage' is right 85% of the time; 40 others are coin flips."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        yes = rng.random() < 0.5
        claims = []
        t0 = i * DAY
        for k, u in enumerate(["sage"] + [f"t{j}" for j in rng.sample(range(40), 8)]):
            right = rng.random() < (0.85 if u == "sage" else 0.5)
            side = (1 if yes else -1) * (1 if right else -1)
            claims.append(Claim(u, side, t0 + k, 0.3 * side * (1 if yes else -1)))
        out.append(Market(f"m{i}", "q", t0, t0 + DAY // 2, t0 + 3 * DAY, int(yes), 0.5, claims, 10))
    return out


def test_bits_added_sign() -> None:
    bets = [
        {"userId": "a", "probBefore": 0.5, "probAfter": 0.8},
        {"userId": "b", "probBefore": 0.8, "probAfter": 0.6},
    ]
    g = bits_added(bets, yes=1)
    assert g["a"] > 0 > g["b"]
    assert bits_added(bets, yes=0)["a"] < 0


def test_gate_keeps_the_skilled_trader() -> None:
    gate, sig = walk_forward(synthetic(), GateConfig(capacity=10, explore=0.3, min_n=3))
    assert gate.rows["sage"].status == "kept"
    kept = [u for u, r in gate.rows.items() if r.status == "kept"]
    assert len(kept) <= 4  # coin flippers rarely clear the lower bound
    ms = synthetic()
    y = np.array([m.yes for m in ms])
    late = slice(200, None)
    assert np.mean(np.sign(sig[late]) == np.where(y[late] == 1, 1, -1)) > 0.7


def test_no_peeking_at_unresolved_markets() -> None:
    gate = TrustGate(GateConfig(capacity=5))
    m = synthetic(1)[0]
    gate.replan(0)
    gate.follow = {c.user for c in m.claims}
    gate.decide(m)
    gate.settle(m.resolve_ms - 1)  # not yet resolved
    assert all(r.n == 0 for r in gate.rows.values())
    gate.settle(m.resolve_ms + 1)
    assert sum(r.n for r in gate.rows.values()) == len(m.claims)


def test_dark_room_stops_looking() -> None:
    gate, _ = walk_forward(synthetic(), GateConfig(capacity=5, explore=0.0, min_n=3))
    probes_after_first_fill = [e for e in gate.events if e.action == "probing"]
    assert len({e.user for e in probes_after_first_fill}) <= 5 + 1


def test_paper_trades_and_beta() -> None:
    price = np.array([0.4, 0.6, 0.5])
    p = np.array([0.6, 0.4, 0.51])
    y = np.array([1.0, 0.0, 1.0])
    pnl = paper_trades(p, price, y, 0.03)
    assert np.isclose(pnl[0], 1 / 0.4 - 1) and np.isclose(pnl[1], 1 / 0.4 - 1) and np.isnan(pnl[2])
    rng = np.random.default_rng(0)
    s = rng.normal(size=2000)
    yy = (rng.random(2000) < 1 / (1 + np.exp(-s))).astype(float)
    assert 0.6 < fit_beta(np.full(2000, 0.5), s, yy) < 1.4
