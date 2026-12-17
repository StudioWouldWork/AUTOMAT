"""Walk-forward paper trading: does listening to proven traders beat the market price?

Strictly out of sample. Markets are ordered by decision time. The gate only learns from markets
that resolved before each decision. The one free parameter per strategy (how hard to lean on the
signal, beta) is fit on the training period and frozen for the test period.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from automat.markets.data import Market, load
from automat.markets.gate import GateConfig, follow_all_signal, walk_forward


@dataclass
class BacktestConfig:
    data: str = "data/markets/manifold"
    out: str = "runs/markets"
    frac: float = 0.5  # decide halfway through each market's life
    min_bets: int = 10
    train_share: float = 0.6  # first 60% of decision times train, the rest test
    edge: float = 0.03  # paper-trade only when the model differs from the price by this much
    boot: int = 2000
    gate: GateConfig = field(default_factory=GateConfig)


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def logloss_bits(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def fit_beta(price: np.ndarray, s: np.ndarray, y: np.ndarray) -> float:
    if not np.any(s):
        return 0.0
    z0 = logit(price)
    scale = float(np.std(s)) or 1.0
    f = lambda b: float(logloss_bits(sigmoid(z0 + b * s / scale), y).mean())  # noqa: E731
    r = minimize_scalar(f, bounds=(-5, 5), method="bounded")
    return float(r.x) / scale


def paper_trades(p: np.ndarray, price: np.ndarray, y: np.ndarray, edge: float) -> np.ndarray:
    """Profit per 1-unit stake at the decision-time price (0 where we don't trade, nan-free).

    Buy YES when the model says YES is underpriced by `edge`, NO when overpriced. No slippage,
    no fees: on a real automated market maker a small stake moves the price a little, so this
    flatters every strategy equally.
    """
    pnl = np.zeros_like(p)
    buy_yes = p - price > edge
    buy_no = price - p > edge
    pnl[buy_yes] = y[buy_yes] / price[buy_yes] - 1
    pnl[buy_no] = (1 - y[buy_no]) / (1 - price[buy_no]) - 1
    pnl[~(buy_yes | buy_no)] = np.nan
    return pnl


def boot_ci(x: np.ndarray, n: int, seed: int = 0) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(cfg: BacktestConfig) -> Path:
    t0 = time.time()
    markets = load(Path(cfg.data), cfg.frac, cfg.min_bets)
    n = len(markets)
    y = np.array([m.yes for m in markets], float)
    price = np.array([m.price for m in markets])
    cut = int(n * cfg.train_share)
    tr, te = slice(0, cut), slice(cut, n)
    out = Path(cfg.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    signals: dict[str, np.ndarray] = {}
    gates = {}
    variants = {
        "trust gate": cfg.gate,
        "dark room (no exploring)": GateConfig(**{**asdict(cfg.gate), "explore": 0.0}),
        "gate, random probes only": GateConfig(**{**asdict(cfg.gate), "pagerank_share": 0.0}),
        "hear everyone (no attention limit)": GateConfig(**{**asdict(cfg.gate), "hear_all": True}),
    }
    for name, gc in variants.items():
        g, s = walk_forward(markets, gc)
        signals[name] = s
        gates[name] = g
    signals["follow all traders equally"] = np.array([follow_all_signal(m) for m in markets])

    rows = []
    preds: dict[str, np.ndarray] = {}
    base = float(y[tr].mean())

    def add(name: str, p: np.ndarray, beta: float | None = None, trades: bool = True) -> None:
        preds[name] = p
        ll = logloss_bits(p[te], y[te])
        d = ll - logloss_bits(price[te], y[te])
        pnl = (
            paper_trades(p[te], price[te], y[te], cfg.edge)
            if trades
            else np.full(te.stop - te.start, np.nan)
        )
        traded = ~np.isnan(pnl)
        rows.append(
            {
                "strategy": name,
                "beta": beta,
                "test_logloss_bits": float(ll.mean()),
                "vs_market_bits": float(d.mean()),
                "vs_market_ci": boot_ci(d, cfg.boot),
                "brier": float(((p[te] - y[te]) ** 2).mean()),
                "accuracy": float(((p[te] > 0.5) == (y[te] > 0.5)).mean()),
                "trades": int(traded.sum()),
                "roi": float(np.nanmean(pnl)) if traded.any() else None,
                "roi_ci": boot_ci(pnl, cfg.boot) if traded.any() else None,
                "pnl": float(np.nansum(pnl)),
            }
        )

    add("market price", price, trades=False)
    add("base rate (train YES share)", np.full(n, base), trades=False)
    for name, s in signals.items():
        b = fit_beta(price[tr], s[tr], y[tr])
        add(name, sigmoid(logit(price) + b * s), b)

    # always-favorite: put 1 unit on whichever side the market favours
    fav = np.where(price[te] >= 0.5, y[te] / price[te] - 1, (1 - y[te]) / (1 - price[te]) - 1)
    favorite = {
        "strategy": "always-favorite (paper bet every market)",
        "accuracy": float(((price[te] >= 0.5) == (y[te] > 0.5)).mean()),
        "trades": int(len(fav)),
        "roi": float(fav.mean()),
        "roi_ci": boot_ci(fav, cfg.boot),
        "pnl": float(fav.sum()),
    }
    rows.append(favorite)

    # calibration of the market itself on the test period
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(price[te], bins) - 1, 0, 9)
    calib = [
        {
            "bin": f"{bins[i]:.1f}-{bins[i + 1]:.1f}",
            "n": int((idx == i).sum()),
            "mean_price": float(price[te][idx == i].mean()) if (idx == i).any() else None,
            "yes_rate": float(y[te][idx == i].mean()) if (idx == i).any() else None,
        }
        for i in range(10)
    ]

    gate = gates["trust gate"]
    kept = sorted(
        [(u, r) for u, r in gate.rows.items() if r.status == "kept"],
        key=lambda kv: -kv[1].lcb(cfg.gate.z),
    )
    ledger = {
        "rows": {
            u: {**asdict(r), "mean_bits": r.mean(), "lcb": r.lcb(cfg.gate.z)}
            for u, r in gate.rows.items()
            if r.n > 0
        },
        "events": [asdict(e) for e in gate.events],
    }
    (out / "ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    status_counts = {}
    for name, g in gates.items():
        c: dict[str, int] = {}
        for r in g.rows.values():
            c[r.status] = c.get(r.status, 0) + 1
        status_counts[name] = {
            "rows": c,
            "events": len(g.events),
            "judged": sum(1 for r in g.rows.values() if r.n >= cfg.gate.min_n),
        }

    def day(ms: int) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))

    summary = {
        "config": asdict(cfg),
        "markets": n,
        "train": cut,
        "test": n - cut,
        "train_window": [day(markets[0].decide_ms), day(markets[cut - 1].decide_ms)],
        "test_window": [day(markets[cut].decide_ms), day(markets[-1].decide_ms)],
        "test_yes_share": float(y[te].mean()),
        "traders_seen": len(gate.seen_users),
        "results": rows,
        "calibration": calib,
        "gates": status_counts,
        "top_kept": [
            {
                "user": u[:6],
                **{k: v for k, v in asdict(r).items() if k != "why"},
                "mean_bits": r.mean(),
                "lcb": r.lcb(cfg.gate.z),
                "why": r.why,
            }
            for u, r in kept[:15]
        ],
        "seconds": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_md(summary, gate), encoding="utf-8")
    plot(out, markets[cut:], price[te], y[te], preds, cfg.edge)
    return out


def _f(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, (tuple, list)):
        return f"[{_f(x[0], nd)}, {_f(x[1], nd)}]"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def summary_md(s: dict, gate) -> str:
    L = [
        f"# Paper trading with the trust gate: Manifold, {s['markets']} resolved markets",
        "",
        f"Train {s['train']} markets (decisions {s['train_window'][0]} to {s['train_window'][1]}), "
        f"test {s['test']} (decisions {s['test_window'][0]} to {s['test_window'][1]}). "
        f"Test YES share {s['test_yes_share']:.2f}. Traders seen: {s['traders_seen']}.",
        "",
        "Log loss is in bits per market (lower is better). 'vs market' is the strategy's log "
        "loss minus the market price's, with a 95% bootstrap interval: negative means it beat "
        "the market. ROI is profit per unit staked on paper trades, at the decision-time price, "
        "no slippage.",
        "",
        "| Strategy | beta | Log loss | vs market [95% CI] | Brier | Accuracy | Trades "
        "| ROI [95% CI] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in s["results"]:
        L.append(
            f"| {r['strategy']} | {_f(r.get('beta'))} | {_f(r.get('test_logloss_bits'))} | "
            f"{_f(r.get('vs_market_bits'), 4)} {_f(r.get('vs_market_ci'), 4)} | "
            f"{_f(r.get('brier'))} | {_f(r.get('accuracy'))} | {r.get('trades', '–')} | "
            f"{_f(r.get('roi'))} {_f(r.get('roi_ci'))} |"
        )
    L += [
        "",
        "## Gates at the end of the run",
        "",
        "| Variant | Judged traders | Kept | Dropped | Probing | Status changes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k, v in s["gates"].items():
        c = v["rows"]
        L.append(
            f"| {k} | {v['judged']} | {c.get('kept', 0)} | {c.get('dropped', 0)} | "
            f"{c.get('probing', 0)} | {v['events']} |"
        )
    L += ["", "## Who the gate kept, and why (top 15, ids shortened)", ""]
    for r in s["top_kept"]:
        L.append(f"- `{r['user']}`: {r['why']}")
    L += [
        "",
        "## Market calibration on the test period",
        "",
        "| Price bin | n | Mean price | YES rate |",
        "| --- | --- | --- | --- |",
    ]
    for c in s["calibration"]:
        L.append(f"| {c['bin']} | {c['n']} | {_f(c['mean_price'])} | {_f(c['yes_rate'])} |")
    L += ["", "## Ledger excerpt: the last 25 status changes", ""]
    for e in gate.events[-25:]:
        L.append(
            f"- {time.strftime('%Y-%m-%d', time.gmtime(e.t_ms / 1000))} `{e.user[:6]}` "
            f"{e.action}: {e.why}"
        )
    return "\n".join(L) + "\n"


def plot(out: Path, test: list[Market], price, y, preds, edge) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    days = [m.decide_ms / 86400e3 for m in test]
    d0 = days[0]
    x = [d - d0 for d in days]
    fav = np.where(price >= 0.5, y / price - 1, (1 - y) / (1 - price) - 1)
    ax[0].plot(x, np.cumsum(fav), label="always-favorite", color="#888")
    for name in ("trust gate", "dark room (no exploring)", "follow all traders equally"):
        p = preds[name][-len(test) :]
        pnl = np.nan_to_num(paper_trades(p, price, y, edge))
        ax[0].plot(x, np.cumsum(pnl), label=name)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel("days into test period")
    ax[0].set_ylabel("cumulative paper profit (units)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Paper P&L, test period")
    for name, p in preds.items():
        if name == "base rate (train YES share)":
            continue
        ll = logloss_bits(p[-len(test) :], y) - logloss_bits(price, y)
        if name == "market price":
            continue
        ax[1].plot(x, np.cumsum(ll), label=name)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("days into test period")
    ax[1].set_ylabel("cumulative log loss minus market's (bits)")
    ax[1].set_title("Below zero = beat the market price")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    plt.close(fig)
