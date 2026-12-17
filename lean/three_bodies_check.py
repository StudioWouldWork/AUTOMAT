"""Numerical check of section 24 of AutomatGeneral.lean: more bodies do not help.

N partners, no flip. Each learns a fraction 1 - c_i of its gap per step; what
partner j learns lands on the others through a coupling network W (columns sum
to one), scaled by the gain k and by the room left below the cap (1 - x_i).
Gaps stay in [0, 1]. For each group size and gain we run 20 random networks
with unequal learners and report how many freeze, how many are chaotic (largest
Lyapunov exponent above 0.01), and the late learning per step.

Run: python lean/three_bodies_check.py
"""

import numpy as np


def network(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    c = r.uniform(0.3, 0.95, n)
    w = r.uniform(0, 1, (n, n))
    np.fill_diagonal(w, 0)
    return c, w / w.sum(0)


def step(x: np.ndarray, k: float, c: np.ndarray, w: np.ndarray) -> np.ndarray:
    learned = (1 - c) * x
    return np.clip(x - learned + k * (w @ learned) * (1 - x), 0, 1)


def one(n: int, k: float, seed: int) -> tuple[float, float, float]:
    c, w = network(n, seed)
    r = np.random.default_rng(1)
    x = r.uniform(0.2, 0.8, n)
    for _ in range(3000):
        x = step(x, k, c, w)
    d0, s, learned, fun = 1e-9, 0.0, [], []
    v = r.standard_normal(n)
    y = x + d0 * v / np.linalg.norm(v)
    for _ in range(3000):
        learned.append(float(((1 - c) * x).sum()))
        x2 = step(x, k, c, w)
        fun.append(float(x.sum() - x2.sum()))
        x, y = x2, step(y, k, c, w)
        d = float(np.linalg.norm(y - x))
        if d == 0:  # the copies merged: as stable as it gets; keep running the main one
            s, y = -np.inf, x.copy()
            continue
        s += np.log(d / d0)
        y = x + (y - x) * d0 / d
    return s / 3000, float(np.mean(learned)), float(np.mean(fun))


if __name__ == "__main__":
    for n in (2, 3, 5):
        print(f"{n} partners:")
        for k in (0.5, 0.9, 1.5, 3.0, 10.0, 20.0):
            runs = [one(n, k, s) for s in range(20)]
            frozen = sum(lr < 1e-3 for _, lr, _ in runs)
            chaos = sum(ly > 0.01 for ly, _, _ in runs)
            lr = np.mean([lr for _, lr, _ in runs])
            fun = max(abs(f) for _, _, f in runs)
            print(
                f"  gain {k:4}: frozen {frozen:2d}/20  chaotic {chaos:2d}/20"
                f"  late learning/step {lr:.3f}  |late net fun/step| <= {fun:.1e}"
            )
