"""Surprise by timescale band: one loop, many frequencies (Haken's slaving principle).

Each surprise stream (count, JEPA, audio, senses) is split into causal Haar-style bands:
band k = mean over the last 2^k steps minus mean over the last 2^(k+1) steps, k = 0..8, plus an
"event" band, the running mean inside the current episode. Every window looks only at the past.

Per band it reports the epiplexity estimate of the band's energy |b|: the floor (mean of the last
2,000 steps), the area above it, the height (largest 2,000-step mean above the floor), and t_half,
the step by which the band has collected half its area.

Then, per 2,000-step window, a ridge regression predicts the next 2^k steps of band k from
(a) its own past and (b) its own past plus band k+1's past (slow to fast), and the reverse: band
k+1's future from its own past, with and without band k's (fast to slow). The gain is the rise in
held-out R^2 from adding the other band.

Gates, fixed before any run is scored (commit 'bands: gates'):
  A. Learning moves from fast to slow: t_half rises with the band's timescale
     (Spearman rho of t_half against k > 0.5 on the count stream).
  B. Slow bands enslave fast ones: the asymmetry (mean slow-to-fast gain minus fast-to-slow gain)
     beats the same asymmetry with episodes shuffled in order by more than 0.05, and the
     slow-to-fast gain is larger in the last third of the run than in the first. The bands share
     their means by construction, so the raw asymmetry is biased; only the margin over the
     shuffled control counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

K = 9  # bands 0..8: 1 to 256 steps
WINDOW = 2000


def causal_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    t = np.arange(1, len(x) + 1)
    lo = np.maximum(t - w, 0)
    return (c[t] - c[lo]) / (t - lo)


def split(x: np.ndarray, cuts: list[int] | None = None) -> dict[str, np.ndarray]:
    x = np.asarray(x, dtype=float)
    means = [causal_mean(x, 2**k) for k in range(K + 1)]
    out = {f"b{k}": means[k] - means[k + 1] for k in range(K)}
    if cuts:
        ev = np.empty_like(x)
        edges = sorted({0, *[c for c in cuts if 0 < c < len(x)], len(x)})
        for a, b in zip(edges[:-1], edges[1:], strict=False):
            ev[a:b] = np.cumsum(x[a:b]) / np.arange(1, b - a + 1)
        out["event"] = ev
    return out


def band_epiplexity(b: np.ndarray, window: int = WINDOW) -> dict[str, Any]:
    e = np.abs(b)
    floor = float(e[-window:].mean())
    excess = e - floor
    area = float(excess.sum())
    roll = causal_mean(e, window)
    pos = np.cumsum(np.clip(excess, 0, None))
    half = int(np.searchsorted(pos, pos[-1] / 2)) if pos[-1] > 0 else None
    return {
        "floor": round(floor, 4),
        "area": round(area, 1),
        "height": round(float(roll.max() - floor), 4),
        "t_half": half,
    }


def _lags(b: np.ndarray, t: np.ndarray, step: int, n: int) -> list[np.ndarray]:
    return [b[np.maximum(t - i * step, 0)] for i in range(n)]


def _r2(xtr, ytr, xte, yte, lam: float = 1e-3) -> float:
    m, s = xtr.mean(0), xtr.std(0) + 1e-9
    a, c = (xtr - m) / s, (xte - m) / s
    a = np.column_stack([a, np.ones(len(a))])
    c = np.column_stack([c, np.ones(len(c))])
    w = np.linalg.solve(a.T @ a + lam * len(a) * np.eye(a.shape[1]), a.T @ ytr)
    var = float(yte.var())
    return max(-1.0, 1.0 - float(((c @ w - yte) ** 2).mean()) / var) if var > 1e-12 else 0.0


def _gain(target: np.ndarray, own: np.ndarray, other: np.ndarray, h: int, ho: int, t: np.ndarray):
    """Held-out R^2 gained by adding `other`'s past to `own`'s past to predict `target` ahead."""
    c = np.concatenate([[0.0], np.cumsum(target)])
    y = (c[np.minimum(t + 1 + h, len(target))] - c[t + 1]) / h
    xa = np.column_stack(_lags(own, t, h, 3))
    xb = np.column_stack([xa, *_lags(other, t, ho, 2)])
    half = len(t) // 2
    ra = _r2(xa[:half], y[:half], xa[half:], y[half:])
    rb = _r2(xb[:half], y[:half], xb[half:], y[half:])
    return rb - ra


def direction(bands: dict[str, np.ndarray], window: int = WINDOW) -> dict[str, Any]:
    n = len(bands["b0"])
    s2f: list[list[float]] = []  # per window, per k
    f2s: list[list[float]] = []
    for start in range(0, n - window, window):
        t = np.arange(start + 2 ** (K - 1), start + window - 2 ** (K - 1))
        if len(t) < 50:
            continue
        a_row, b_row = [], []
        for k in range(K - 1):
            fast, slow = bands[f"b{k}"], bands[f"b{k + 1}"]
            a_row.append(_gain(fast, fast, slow, 2**k, 2 ** (k + 1), t))
            b_row.append(_gain(slow, slow, fast, 2 ** (k + 1), 2**k, t))
        s2f.append(a_row)
        f2s.append(b_row)
    if not s2f:
        return {}
    a, b = np.array(s2f), np.array(f2s)
    third = max(len(a) // 3, 1)
    return {
        "windows": len(a),
        "slow_to_fast": round(float(a.mean()), 4),
        "fast_to_slow": round(float(b.mean()), 4),
        "asymmetry": round(float(a.mean() - b.mean()), 4),
        "slow_to_fast_by_k": [round(float(v), 4) for v in a.mean(0)],
        "fast_to_slow_by_k": [round(float(v), 4) for v in b.mean(0)],
        "slow_to_fast_first_third": round(float(a[:third].mean()), 4),
        "slow_to_fast_last_third": round(float(a[-third:].mean()), 4),
    }


def _spearman(x: list[float], y: list[float]) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else 0.0


def shuffle_episodes(x: np.ndarray, cuts: list[int] | None, seed: int = 0, block: int = 512):
    edges = sorted({0, *[c for c in (cuts or range(block, len(x), block)) if 0 < c < len(x)]})
    edges.append(len(x))
    pieces = [x[a:b] for a, b in zip(edges[:-1], edges[1:], strict=False)]
    order = np.random.default_rng(seed).permutation(len(pieces))
    return np.concatenate([pieces[i] for i in order])


def analyse(
    streams: dict[str, np.ndarray], cuts: list[int] | None = None, control: bool = True
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, x in streams.items():
        x = np.asarray(x, dtype=float)
        if len(x) < 3 * WINDOW or not np.isfinite(x).all() or x.std() == 0:
            continue
        bands = split(x, cuts)
        epi = {k: band_epiplexity(v) for k, v in bands.items()}
        halves = [epi[f"b{k}"]["t_half"] for k in range(K)]
        res: dict[str, Any] = {"epiplexity": epi}
        if all(h is not None for h in halves):
            res["gate_a_rho"] = round(_spearman(list(range(K)), halves), 3)
        d = direction(bands)
        res["direction"] = d
        if control and d:
            sh = direction(split(shuffle_episodes(x, cuts), None))
            res["control_asymmetry"] = sh.get("asymmetry")
        out[name] = res
    c = out.get("count", {})
    d = c.get("direction", {})
    out["gates"] = {
        "A": c.get("gate_a_rho") is not None and c["gate_a_rho"] > 0.5,
        "B": bool(d)
        and c.get("control_asymmetry") is not None
        and d["asymmetry"] - c["control_asymmetry"] > 0.05
        and d["slow_to_fast_last_third"] > d["slow_to_fast_first_third"],
    }
    return out
