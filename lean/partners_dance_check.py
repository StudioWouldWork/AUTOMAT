"""Numerical check of section 23 of AutomatGeneral.lean: two partners dance.

Each partner has a gap (resolvable surprise above its noise floor). Each step
it learns a fraction 1 - c of its own gap, and a fraction k of what its
partner learned becomes new surprise for it. Joint fun is the drop in the
pair's total gap. Pressure counts steps of joint fun <= eps; at theta the
pair flips into a new shared game with gaps in [g, G].

Run: python lean/partners_dance_check.py
"""

import random


def run(c, k, eps, theta, g, G, steps, flip=True, gaps=None, x=None, y=None, seed=0):
    rnd = random.Random(seed)
    x = G * rnd.random() if x is None else x
    y = G * rnd.random() if y is None else y
    p, out, flips = 0, [], []
    for n in range(steps):
        fn = (1 - k) * (1 - c) * (x + y)
        out.append((x, y, fn))
        if fn <= eps:
            if flip and p + 1 >= theta:
                x, y = gaps(n, rnd) if gaps else (g, g)
                p = 0
                flips.append(n)
                continue
            p += 1
        else:
            p = 0
        x, y = c * x + k * (1 - c) * y, c * y + k * (1 - c) * x
    return out, flips


def check(c, k, eps, theta, g, G, label, **kw):
    fresh = (1 - k) * (1 - c) * 2 * g > eps  # the theorem's assumption
    out, flips = run(c, k, eps, theta, g, G, 5000, **kw)
    xs = [v for s in out for v in s[:2]]
    tail = [s[0] + s[1] for s in out[2500:]]
    total_fun = sum(s[2] for s in out)
    gaps_between = [b - a for a, b in zip(flips, flips[1:], strict=False)]
    print(
        f"{label:28s} fresh>eps: {str(fresh):5s} in box: {min(xs) >= 0 and max(xs) <= G}"
        f"  flips: {len(flips):4d}"
        f"  gap between flips: {min(gaps_between, default=0)}"
        f"..{max(gaps_between, default=0)}"
        f"  late total gap: {min(tail):.3f}..{max(tail):.3f}  total fun: {total_fun:8.1f}"
    )
    return out, flips


if __name__ == "__main__":
    base = dict(c=0.9, k=0.6, eps=0.01, theta=20, g=0.5, G=1.0)
    print("with the flip (the dance):")
    check(**base, label="  same gaps each flip")
    _, fl = run(**base, steps=5000)
    period = {b - a for a, b in zip(fl, fl[1:], strict=False)}
    print(f"  periods seen with fixed gaps: {sorted(period)}  (one value = a cycle)")
    check(
        **base,
        label="  random gaps in [g, G]",
        gaps=lambda n, r: (r.uniform(0.5, 1.0), r.uniform(0.5, 1.0)),
    )
    for k in (0.0, 0.3, 0.8, 0.95):
        check(**{**base, "k": k}, label=f"  coupling k = {k}")
    print("without the flip (coupling alone):")
    for k in (0.0, 0.6, 0.99):
        out, _ = run(**{**base, "k": k}, steps=5000, flip=False)
        print(
            f"  k = {k:4}: total gap at 0, 100, 1000, 4999 = "
            + ", ".join(f"{out[i][0] + out[i][1]:.2e}" for i in (0, 100, 1000, 4999))
        )
    out, _ = run(**{**base, "k": 1.0}, steps=5000, flip=False, x=0.9, y=0.1)
    t0, t1 = out[0][0] + out[0][1], out[-1][0] + out[-1][1]
    print(
        f"  k = 1.0 (pure exchange): total gap {t0:.3f} -> {t1:.3f},"
        f" each learns {(1 - 0.9) * out[-1][0]:.3f}/step, joint fun {out[-1][2]:.3f}"
    )
    out, _ = run(**base, steps=200, flip=False, x=0.9, y=0.1)
    print(
        "  partners fall into step: |x - y| at 0, 10, 50 = "
        + ", ".join(f"{abs(out[i][0] - out[i][1]):.2e}" for i in (0, 10, 50))
    )
