"""Numerical check of section 31 of AutomatGeneral.lean: the trust gate.

A learner tracks K binary facts about its world as log-odds. It gets a slow
ground stream (every 5 steps it sees one fact, misread 10% of the time, so a
look is worth log(0.9/0.1) of evidence) and a fast partner stream (one claim a
step about a random fact, right with probability rho, otherwise the opposite:
confabulation). Its grounded surprise is the mean bits it pays,
-log2 p(true value), over all facts.

Three listeners: one that ignores the partner, one that believes every claim
as if it were a look at the ground (no gate), and one with the gate. The gate
scores the partner only on facts the learner already knows from the ground (at
least 3 looks, all agreeing) and weighs each claim by the evidence its
estimated accuracy a is worth, log(a / (1 - a)), or not at all when a is at
most one half: precision weighting earned against the ground.

Run: python lean/trust_gate_check.py
"""

import numpy as np


def run(rho: float, mode: str, K: int = 200, T: int = 20000, seed: int = 0) -> list[float]:
    r = np.random.default_rng(seed)
    truth = r.integers(0, 2, K)
    logodds = np.zeros(K)  # evidence that each fact is 1
    look = np.log(0.9 / 0.1)
    gro = np.zeros((K, 2))  # ground looks per fact: [saw 0, saw 1]
    right, checked = 1.0, 2.0  # partner accuracy estimate, starting at one half
    curve = []
    for t in range(T):
        if t % 5 == 0:  # the ground: slow and a little noisy
            i = r.integers(K)
            seen = truth[i] ^ int(r.random() < 0.1)
            gro[i, seen] += 1
            logodds[i] += look if seen else -look
        i = r.integers(K)  # the partner: fast, right with probability rho
        claim = truth[i] if r.random() < rho else 1 - truth[i]
        if gro[i].sum() >= 3 and min(gro[i]) == 0:
            right += claim == int(np.argmax(gro[i]))
            checked += 1
        a = right / checked
        w = look if mode == "believe" else 0.0
        if mode == "gate" and a > 0.5:
            w = float(np.log(a / (1 - a)))
        logodds[i] += w if claim else -w
        if t % 1000 == 999:
            p1 = 1 / (1 + np.exp(-np.clip(logodds, -30, 30)))
            p = np.where(truth == 1, p1, 1 - p1)
            curve.append(float(np.mean(-np.log2(np.maximum(p, 1e-12)))))
    return curve


if __name__ == "__main__":
    print("grounded surprise (bits per fact) at steps 1k, 5k, 10k, 20k")
    for rho in (0.95, 0.7, 0.5, 0.3, 0.05):
        print(f"partner right {rho:.0%} of the time:")
        for mode in ("ignore", "believe", "gate"):
            c = np.mean([run(rho, mode, seed=s) for s in range(5)], axis=0)
            print(f"  {mode:8s}" + "".join(f"{c[i]:8.3f}" for i in (0, 4, 9, 19)))
