"""Numerical check of section 32 of AutomatGeneral.lean: a partner that chooses.

Same world as trust_gate_check.py: 200 binary facts as log-odds, a slow ground
stream (every 5 steps, misread 10% of the time) and a fast partner (one claim a
step). The partner is strategic: it lies on every fact the listener cannot
check yet (fewer than 3 agreeing ground looks), and tells the truth where it
can be checked. Listeners:

  gate          section 31's gate: scores the partner on checkable facts only
  spot q        the gate plus random spot checks: with probability q a claim is
                checked by an extra ground look the partner cannot predict; a
                caught lie closes the gate for good
  honest        the gate, against an honest partner, for comparison

Run: python lean/cheap_talk_check.py
"""

import numpy as np

LOOK = float(np.log(0.9 / 0.1))


def run(mode: str, q: float = 0.0, K: int = 200, T: int = 20000, seed: int = 0):
    r = np.random.default_rng(seed)
    truth = r.integers(0, 2, K)
    logodds = np.zeros(K)
    gro = np.zeros((K, 2))
    right, checked, shut = 1.0, 2.0, False
    curve = []
    for t in range(T):
        if t % 5 == 0:
            i = r.integers(K)
            seen = truth[i] ^ int(r.random() < 0.1)
            gro[i, seen] += 1
            logodds[i] += LOOK if seen else -LOOK
        i = r.integers(K)
        checkable = gro[i].sum() >= 3 and min(gro[i]) == 0
        lie = mode != "honest" and not checkable
        claim = 1 - truth[i] if lie else truth[i]
        if checkable:
            right += claim == int(np.argmax(gro[i]))
            checked += 1
        if mode == "spot" and not shut and r.random() < q:
            seen = truth[i] ^ int(r.random() < 0.1)  # an extra look the partner can't foresee
            shut = claim != seen and lie  # caught (a misread alone is not taken as a lie)
        a = right / checked
        w = float(np.log(a / (1 - a))) if a > 0.5 and not shut else 0.0
        logodds[i] += w if claim else -w
        if t % 1000 == 999:
            p1 = 1 / (1 + np.exp(-np.clip(logodds, -30, 30)))
            p = np.where(truth == 1, p1, 1 - p1)
            curve.append(float(np.mean(-np.log2(np.maximum(p, 1e-12)))))
    return curve, shut


if __name__ == "__main__":
    print("grounded surprise (bits per fact) at steps 1k, 5k, 10k, 20k; 5 seeds")
    rows = [("honest", 0.0), ("gate", 0.0), ("spot", 0.001), ("spot", 0.01), ("spot", 0.05)]
    for mode, q in rows:
        res = [run(mode, q, seed=s) for s in range(5)]
        c = np.mean([cv for cv, _ in res], axis=0)
        caught = sum(sh for _, sh in res)
        label = f"spot q={q}" if mode == "spot" else mode
        tail = f"   liar caught in {caught}/5" if mode == "spot" else ""
        print(f"  {label:12s}" + "".join(f"{c[i]:8.3f}" for i in (0, 4, 9, 19)) + tail)
