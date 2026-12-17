"""Numerical check of sections 33 to 35 of AutomatGeneral.lean: the cost of looking.

1. Blind search: a random-order classical search for one marked item among N.
   Average checks to find it, and the success rate within N/2 checks.
2. A partner's hint: a true hint of b bits narrows the search to N / 2^b items.
   A false hint (the mark is outside the named set) is checked against the
   ground, which costs the whole named set before the searcher gives up.
3. Grover's algorithm, simulated classically on its state vector: the number
   of iterations to the best success chance, against sqrt(N). This is a
   simulation of the textbook algorithm, not a proof of the lower bound.

Run: python lean/blind_search_check.py
"""

import numpy as np


def classical_search(N: int, trials: int, rng) -> tuple[float, float]:
    costs = []
    for _ in range(trials):
        mark = rng.integers(N)
        order = rng.permutation(N)
        costs.append(int(np.where(order == mark)[0][0]) + 1)
    costs = np.array(costs)
    return costs.mean(), (costs <= N // 2).mean()


def hinted_search(N: int, bits: int, trials: int, rng, honest: bool) -> float:
    size = max(1, N >> bits)
    costs = []
    for _ in range(trials):
        mark = rng.integers(N)
        # an honest hint names the block holding the mark; a false one names the next block
        start = (mark // size) * size if honest else ((mark // size + 1) * size) % N
        block = np.arange(start, start + size)
        order = rng.permutation(block)
        hit = np.where(order == mark)[0]
        if len(hit):
            costs.append(int(hit[0]) + 1)
        else:
            # every item named was checked and failed; then search the rest blind
            rest = rng.permutation(np.setdiff1d(np.arange(N), block))
            costs.append(size + int(np.where(rest == mark)[0][0]) + 1)
    return float(np.mean(costs))


def grover(N: int) -> tuple[int, float]:
    """Return the iteration count at the first peak of the success chance, and that chance."""
    amp = np.full(N, 1 / np.sqrt(N))
    mark = 0
    best_it, best_p = 0, amp[mark] ** 2
    for it in range(1, 4 * int(np.sqrt(N)) + 2):
        amp[mark] = -amp[mark]  # oracle: flip the sign of the marked item
        amp = 2 * amp.mean() - amp  # diffusion: reflect about the mean
        p = amp[mark] ** 2
        if p < best_p:
            break  # past the first peak: more iterations rotate past the mark
        best_it, best_p = it, p
    return best_it, best_p


def main():
    rng = np.random.default_rng(0)
    print("1. Blind classical search (1,000 trials each)")
    print(f"{'N':>6} {'mean checks':>12} {'(N+1)/2':>8} {'P(found by N/2)':>16}")
    for N in [16, 64, 256, 1024, 4096]:
        mean, half = classical_search(N, 1000, rng)
        print(f"{N:>6} {mean:>12.1f} {(N + 1) / 2:>8.1f} {half:>16.3f}")

    print("\n2. A partner's hint, N = 1024 (1,000 trials each)")
    print(f"{'bits':>5} {'true hint':>10} {'false hint':>11}")
    for b in [0, 2, 4, 6, 8, 10]:
        t = hinted_search(1024, b, 1000, rng, honest=True)
        f = hinted_search(1024, b, 1000, rng, honest=False) if b > 0 else float("nan")
        print(f"{b:>5} {t:>10.1f} {f:>11.1f}")

    print("\n3. Grover, simulated on its state vector")
    print(f"{'N':>6} {'iters':>11} {'pi/4 sqrt N':>12} {'P(success)':>11} {'classical N/2':>14}")
    for N in [16, 64, 256, 1024, 4096, 16384]:
        it, p = grover(N)
        print(f"{N:>6} {it:>11} {np.pi / 4 * np.sqrt(N):>12.1f} {p:>11.4f} {N / 2:>14.0f}")


if __name__ == "__main__":
    main()
