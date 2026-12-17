"""Turn cached Manifold bets into what the router sees at a decision time.

For each market we fix a decision time `d` (a fraction of the way from creation to close). At `d`
the router may only see bets placed before `d`. What each trader claimed is their net position
at `d`; whether it checked out is only known once the market resolves.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from automat.markets.manifold import fetch_bets

EPS = 1e-4


def clip(p: float) -> float:
    return min(1 - EPS, max(EPS, p))


@dataclass
class Claim:
    """One trader's stance in one market, as of the decision time."""

    user: str
    side: int  # +1 holds net YES, -1 net NO
    first_ms: int  # when they first bet (for the who-led-whom graph)
    bits: float  # log-score bits their bets added to the market price (known at settlement)


@dataclass
class Market:
    id: str
    question: str
    created_ms: int
    decide_ms: int
    resolve_ms: int
    yes: int  # 1 if resolved YES
    price: float  # market probability at the decision time
    claims: list[Claim] = field(default_factory=list)
    n_bets_before: int = 0


def bits_added(bets: list[dict], yes: int) -> dict[str, float]:
    """Per trader: sum over their bets of log2 P_after(outcome) - log2 P_before(outcome).

    Positive means their trading moved the price toward what happened. This is the "bits saved"
    of the gate rule, measured against the market rather than against nothing.
    """
    out: dict[str, float] = {}
    for b in bets:
        pb, pa = b.get("probBefore"), b.get("probAfter")
        if pb is None or pa is None or b.get("isCancelled"):
            continue
        if yes:
            g = math.log2(clip(pa)) - math.log2(clip(pb))
        else:
            g = math.log2(clip(1 - pa)) - math.log2(clip(1 - pb))
        out[b["userId"]] = out.get(b["userId"], 0.0) + g
    return out


def build_market(m: dict, bets: list[dict], frac: float, min_bets: int) -> Market | None:
    created = m["createdTime"]
    end = min(x for x in (m.get("closeTime"), m.get("resolutionTime")) if x)
    if end <= created:
        return None
    decide = int(created + frac * (end - created))
    before = [
        b
        for b in bets
        if b["createdTime"] < decide and not b.get("isCancelled") and b.get("probAfter") is not None
    ]
    if len(before) < min_bets:
        return None
    yes = 1 if m["resolution"] == "YES" else 0
    price = clip(before[-1]["probAfter"])
    net: dict[str, float] = {}
    first: dict[str, int] = {}
    for b in before:
        u = b["userId"]
        sh = b.get("shares") or 0.0
        net[u] = net.get(u, 0.0) + (sh if b["outcome"] == "YES" else -sh)
        first.setdefault(u, b["createdTime"])
    gained = bits_added(bets, yes)
    claims = [
        Claim(u, 1 if v > 0 else -1, first[u], gained.get(u, 0.0))
        for u, v in net.items()
        if abs(v) > 1e-6
    ]
    claims.sort(key=lambda c: c.first_ms)
    return Market(
        m["id"],
        m["question"],
        created,
        decide,
        m["resolutionTime"],
        yes,
        price,
        claims,
        len(before),
    )


def load(root: Path, frac: float = 0.5, min_bets: int = 10) -> list[Market]:
    metas = [
        json.loads(x) for x in (root / "markets.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    out = []
    for m in metas:
        f = root / "bets" / f"{m['id']}.json.gz"
        if not f.exists():
            continue
        mk = build_market(m, fetch_bets(m["id"], root / "bets"), frac, min_bets)
        if mk is not None:
            out.append(mk)
    out.sort(key=lambda x: x.decide_ms)
    return out
