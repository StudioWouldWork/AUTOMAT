"""byte-match autocorrelation by FFT: R(d) = P(x[i] == x[i+d]) for d = 1..4096, per slice, vs chance
(sum of squared symbol frequencies); prints the strongest distances and local peaks."""
import sys, numpy as np
for sl in sys.argv[1:]:
    x = np.fromfile(sl, dtype=np.uint8); N = len(x); M = 1 << int(np.ceil(np.log2(2 * N)))
    R = np.zeros(4097); syms, cnt = np.unique(x, return_counts=True); chance = ((cnt / N) ** 2).sum()
    for s in syms[np.argsort(-cnt)][:64]:
        f = np.fft.rfft((x == s).astype(np.float32), M); R += np.fft.irfft(f * np.conj(f), M)[:4097]
    R = R / (N - np.arange(4097)); R[0] = 0; lift = R / chance
    # local peaks: R(d) above both neighbours and the median of d-8..d+8
    pk = [d for d in range(9, 4089) if R[d] > R[d-1] and R[d] > R[d+1] and R[d] > 1.15 * np.median(R[d-8:d+9])]
    pk = sorted(pk, key=lambda d: -R[d] / np.median(R[d-8:d+9]))[:8]
    top = np.argsort(-R[1:])[:8] + 1
    print(sl, "N", N, "chance %.4f" % chance)
    print("  strongest d:", ", ".join(f"{d}:{lift[d]:.2f}x" for d in top))
    print("  peaks over neighbourhood:", ", ".join(f"{d}:{R[d]/np.median(R[d-8:d+9]):.2f}" for d in pk))
