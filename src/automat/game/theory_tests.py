"""Two tests on recorded runs (swap_rows.npz), CPU only.

1. The reduced core loop. Today the senses are joined by taking the loudest z-score. The loop
   in the architecture doc lets them settle: each sense's weight (precision) is the inverse of
   how far it has lately sat from the shared belief, the belief is the precision-weighted mean,
   and the two are iterated a few times per step until they agree. Both are scored on how well
   they mark true events (map change, battle start, text box opening) up to 4 steps late (AUC).

2. What precedes discovery. A discovery is the first step in a new true map. For each, the 2,000
   steps before it are compared with 2,000-step windows that end at random non-discovery steps
   (at least 2,000 steps from any discovery), on three candidate flip signals:
   - flat: how little learning there was (minus the size of learning progress, the change in
     mean surprise between the last 1,000 steps and the 1,000 before);
   - spike: the largest sense z-score in the last 200 steps;
   - slaving loss: how much the coupling of slow to fast surprise fell (correlation of the
     256-step band with the 4-step band's energy, last 1,000 steps minus the 1,000 before,
     negated).
   Each signal's AUC says how well it tells a pre-discovery window from a random one.

Gates, fixed before any run is scored (commit 'theory tests: gates'):
  Loop. The settled signal's late event AUC beats the loudest-sense AUC on average over runs
        with two or more live senses, and in at least 60% of those runs.
  Flip. A signal precedes discovery if its pooled AUC is above 0.6 and above 0.5 in at least
        60% of runs with three or more discoveries. The flip should listen to the best such
        signal; if none passes, the data names no flip signal.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from automat.game.bands import causal_mean

MAP, BATTLE, TEXT = 0, 3, 23
SENSES = ("count", "place", "jepa", "audio")


def events(ram_prev: np.ndarray, ram_cur: np.ndarray) -> np.ndarray:
    return (
        (ram_prev[:, MAP] != ram_cur[:, MAP])
        | ((ram_prev[:, BATTLE] == 0) & (ram_cur[:, BATTLE] > 0))
        | ((ram_prev[:, TEXT] == 0) & (ram_cur[:, TEXT] > 0))
    )


def auc(score: np.ndarray, label: np.ndarray) -> float | None:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return None
    r = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable"), kind="stable") + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def late(x: np.ndarray, lag: int = 4) -> np.ndarray:
    out = x.copy()
    for k in range(1, lag + 1):
        out[:-k] = np.maximum(out[:-k], x[k:])
    return out


def zscore(x: np.ndarray, alpha: float = 0.001) -> np.ndarray:
    """Causal running z-score."""
    out = np.zeros_like(x, dtype=float)
    m, v = float(x[0]), 1.0
    for t, xi in enumerate(x):
        out[t] = (xi - m) / np.sqrt(v + 1e-9) if t > 20 else 0.0
        m += alpha * (xi - m)
        v += alpha * ((xi - m) ** 2 - v)
    return out


def settle(z: np.ndarray, iters: int = 3, alpha: float = 0.01) -> np.ndarray:
    """z: (T, S) sense z-scores. Precision-weighted belief, iterated to agreement each step."""
    t_len, s = z.shape
    dev = np.ones(s)  # running squared distance of each sense from the belief
    out = np.zeros(t_len)
    for t in range(t_len):
        b = float(z[t].mean())
        for _ in range(iters):
            w = 1.0 / (dev + 1e-3)
            b = float((w * z[t]).sum() / w.sum())
        dev += alpha * ((z[t] - b) ** 2 - dev)
        out[t] = b
    return out


def core_loop(d: dict[str, np.ndarray]) -> dict[str, Any] | None:
    live = [k for k in SENSES if k in d and np.std(d[k]) > 1e-9]
    if len(live) < 2:
        return None
    z = np.column_stack([zscore(np.asarray(d[k], dtype=float)) for k in live])
    ev = events(d["ram_prev"], d["ram_cur"])
    loud, fused = z.max(1), settle(z)
    return {
        "senses": live,
        "loudest_auc": round(auc(late(loud), ev) or 0.0, 4),
        "settled_auc": round(auc(late(fused), ev) or 0.0, 4),
        "events": int(ev.sum()),
    }


def _discoveries(maps: np.ndarray) -> list[int]:
    seen, out = set(), []
    for t, m in enumerate(maps.tolist()):
        if m not in seen:
            if seen:
                out.append(t)
            seen.add(m)
    return out


def _features(count: np.ndarray, senses_z: np.ndarray, b8: np.ndarray, e2: np.ndarray, t: int):
    flat = -abs(float(count[t - 2000 : t - 1000].mean() - count[t - 1000 : t].mean()))
    spike = float(senses_z[t - 200 : t].max())

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else 0.0

    before = corr(b8[t - 2000 : t - 1000], e2[t - 2000 : t - 1000])
    now = corr(b8[t - 1000 : t], e2[t - 1000 : t])
    return flat, spike, before - now


def precedes(d: dict[str, np.ndarray], seed: int = 0) -> dict[str, Any]:
    count = np.asarray(d["count"], dtype=float)
    n = len(count)
    disc = [t for t in _discoveries(d["ram_cur"][:, MAP]) if t >= 2000]
    sz = d["senses"] if "senses" in d and np.std(d["senses"]) > 1e-9 else zscore(count)
    b8 = causal_mean(count, 256) - causal_mean(count, 512)
    e2 = np.abs(causal_mean(count, 4) - causal_mean(count, 8))
    far = np.ones(n, bool)
    far[:2000] = False
    for t in disc:
        far[max(t - 2000, 0) : t + 2000] = False
    pool = np.flatnonzero(far)
    rng = np.random.default_rng(seed)
    rand = (
        rng.choice(pool, size=min(len(pool), max(3 * len(disc), 30)), replace=False)
        if len(pool)
        else []
    )
    pos = [_features(count, sz, b8, e2, t) for t in disc]
    neg = [_features(count, sz, b8, e2, int(t)) for t in rand]
    return {"discoveries": len(disc), "pos": pos, "neg": neg}


def flip_summary(per_run: list[dict[str, Any]]) -> dict[str, Any]:
    names = ("flat", "spike", "slaving_loss")
    pos = np.array([f for r in per_run for f in r["pos"]]).reshape(-1, 3)
    neg = np.array([f for r in per_run for f in r["neg"]]).reshape(-1, 3)
    out: dict[str, Any] = {"discoveries": len(pos), "random_windows": len(neg)}
    rich = [r for r in per_run if r["discoveries"] >= 3 and r["neg"]]
    best, best_auc = None, 0.0
    for i, name in enumerate(names):
        lab = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        pooled = auc(np.r_[pos[:, i], neg[:, i]], lab) if len(pos) and len(neg) else None
        runs = []
        for r in rich:
            p, q = np.array(r["pos"])[:, i], np.array(r["neg"])[:, i]
            a = auc(np.r_[p, q], np.r_[np.ones(len(p), bool), np.zeros(len(q), bool)])
            if a is not None:
                runs.append(a)
        share = float(np.mean([a > 0.5 for a in runs])) if runs else 0.0
        passes = pooled is not None and pooled > 0.6 and share >= 0.6
        out[name] = {
            "pooled_auc": round(pooled or 0, 4),
            "runs_above_half": round(share, 3),
            "passes": passes,
        }
        if passes and pooled is not None and pooled > best_auc:
            best, best_auc = name, pooled
    out["flip_signal"] = best
    return out


def run(paths: list[str]) -> dict[str, Any]:
    from pathlib import Path

    loops, pre = {}, []
    for p in paths:
        f = Path(p) / "swap_rows.npz"
        if not f.exists():
            continue
        d = dict(np.load(f))
        if len(d.get("count", [])) < 5000:
            continue
        cl = core_loop(d)
        if cl:
            loops[p] = cl
        r = precedes(d)
        r["run"] = p
        pre.append(r)
    wins = [v["settled_auc"] > v["loudest_auc"] for v in loops.values()]
    mean_gain = (
        float(np.mean([v["settled_auc"] - v["loudest_auc"] for v in loops.values()]))
        if loops
        else 0.0
    )
    return {
        "loop": {
            "runs": loops,
            "mean_gain": round(mean_gain, 4),
            "share_won": round(float(np.mean(wins)), 3) if wins else None,
            "gate": bool(wins) and mean_gain > 0 and float(np.mean(wins)) >= 0.6,
        },
        "flip": flip_summary(pre),
        "flip_per_run": {r["run"]: r["discoveries"] for r in pre},
    }
