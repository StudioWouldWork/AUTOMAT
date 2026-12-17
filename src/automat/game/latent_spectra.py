"""Each latent dimension as a vibrating string: the spectra of the image JEPA's latent.

The frozen JEPA encodes every saved screen of a run to its 256-d latent (layer-normed, as the
scorer sees it). Each dimension is then a time series. Per dimension:

- slowness: mean squared step-to-step change over variance (Wiskott and Sejnowski 2002). A white
  noise series scores 2; a slow one near 0.
- a Welch power spectrum (Hann windows of 256 steps, half overlap) and its spectral centroid.
- wraps: whether it behaves like a phase that wraps around (long slow stretches cut by jumps
  across most of its range).

Linear slow feature analysis on the whitened latent gives a reference set of slow directions.

Gates, fixed before any run is scored (commit 'latent spectra: gates'):
  C1. Slowness is spread, not one lump: the 90th to 10th percentile ratio of slowness exceeds 10,
      or the bimodality coefficient of log slowness exceeds 0.555. With time-shuffled latents
      (the control) C1 must fail.
  C2. The slowest 10% of dimensions read map, battle and text box off the latent better than the
      fastest 10% (ridge, trained on all runs but the last, scored on the last run) on at least
      two of the three.
  C3. Given JEPAs in order of training data, the number of slow dimensions (slowness < 0.1) on the
      same screens rises with each.
Story flags are not in the saved chunks, so C2 uses map, battle and text box.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SLOW = 0.1  # slowness below this counts as a slow dimension
MAP, BATTLE, TEXT = 0, 3, 23


def slowness(z: np.ndarray, runs: list[int]) -> np.ndarray:
    """Per dimension, pooled over runs: E[dz^2] / var(z). `runs` gives each run's length."""
    num, den, edges = 0.0, 0.0, np.cumsum([0, *runs])
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        seg = z[a:b]
        if len(seg) < 3:
            continue
        num = num + (np.diff(seg, axis=0) ** 2).sum(0)
        den = den + ((seg - seg.mean(0)) ** 2).sum(0) * (len(seg) - 1) / len(seg)
    return np.asarray(num) / (np.asarray(den) + 1e-12)


def welch(x: np.ndarray, seg: int = 256) -> np.ndarray:
    """Mean power spectrum of each column, Hann windows with half overlap."""
    w = np.hanning(seg)
    starts = range(0, len(x) - seg + 1, seg // 2)
    ps = [
        np.abs(np.fft.rfft((x[s : s + seg] - x[s : s + seg].mean(0)) * w[:, None], axis=0)) ** 2
        for s in starts
    ]
    return np.mean(ps, axis=0) if ps else np.zeros((seg // 2 + 1, x.shape[1]))


def wraps(z: np.ndarray, jump: float = 0.7) -> list[int]:
    """Dimensions that move slowly but now and then jump across most of their range."""
    lo, hi = np.percentile(z, 1, axis=0), np.percentile(z, 99, axis=0)
    d = np.abs(np.diff(z, axis=0))
    big = d > jump * (hi - lo + 1e-9)
    out = []
    for k in range(z.shape[1]):
        n = int(big[:, k].sum())
        calm = d[~big[:, k], k]
        if n >= 5 and calm.size and (calm**2).mean() / (z[:, k].var() + 1e-12) < SLOW:
            out.append(k)
    return out


def sfa(z: np.ndarray, runs: list[int], n: int) -> np.ndarray:
    """Linear SFA: the n directions of the whitened latent that change slowest."""
    zc = z - z.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(zc.T))
    keep = vals > 1e-8 * vals.max()
    white = vecs[:, keep] / np.sqrt(vals[keep])
    y = zc @ white
    edges = np.cumsum([0, *runs])
    dy = np.concatenate(
        [np.diff(y[a:b], axis=0) for a, b in zip(edges[:-1], edges[1:], strict=False)]
    )
    _, slow_vecs = np.linalg.eigh(np.cov(dy.T))
    return y @ slow_vecs[:, :n]


def _bimodality(x: np.ndarray) -> float:
    n = len(x)
    m, s = x.mean(), x.std() + 1e-12
    g = ((x - m) ** 3).mean() / s**3
    k = ((x - m) ** 4).mean() / s**4 - 3
    return float((g**2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def _ridge_acc(xtr, ytr, xte, yte, classes) -> float:
    m, s = xtr.mean(0), xtr.std(0) + 1e-6
    a = np.hstack([(xtr - m) / s, np.ones((len(xtr), 1))])
    c = np.hstack([(xte - m) / s, np.ones((len(xte), 1))])
    t = np.stack([(ytr == k).astype(float) for k in classes], 1)
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ t)
    got = np.array(classes)[(c @ w).argmax(1)]
    return round(float((got == yte).mean()), 3)


def read(feats: np.ndarray, ram: np.ndarray, runs: list[int]) -> dict[str, float | None]:
    """Map, battle and text box read linearly; train on all runs but the last, score the last."""
    cut = int(np.sum(runs[:-1]))
    out: dict[str, float | None] = {}
    for name, col in (("map", MAP), ("battle", BATTLE), ("text", TEXT)):
        y = ram[:, col] if name == "map" else (ram[:, col] > 0).astype(int)
        classes = sorted(set(y[:cut].tolist()))
        if len(classes) < 2 or cut == 0 or cut == len(y):
            out[name] = None
            continue
        out[name] = _ridge_acc(feats[:cut], y[:cut], feats[cut:], y[cut:], classes)
    return out


def analyse(z: np.ndarray, ram: np.ndarray, runs: list[int], seed: int = 0) -> dict[str, Any]:
    sl = slowness(z, runs)
    order = np.argsort(sl)
    tenth = max(len(sl) // 10, 1)
    slow_dims, fast_dims = order[:tenth], order[-tenth:]
    ps = welch(z)
    f = np.fft.rfftfreq(256)
    centroid = (ps * f[:, None]).sum(0) / (ps.sum(0) + 1e-12)
    ratio = float(np.percentile(sl, 90) / max(np.percentile(sl, 10), 1e-9))
    bc = _bimodality(np.log(sl + 1e-9))
    shuffled = z[np.random.default_rng(seed).permutation(len(z))]
    sl_c = slowness(shuffled, [len(z)])
    ratio_c = float(np.percentile(sl_c, 90) / max(np.percentile(sl_c, 10), 1e-9))
    bc_c = _bimodality(np.log(sl_c + 1e-9))
    slow_read = read(z[:, slow_dims], ram, runs)
    fast_read = read(z[:, fast_dims], ram, runs)
    sfa_read = read(sfa(z, runs, tenth), ram, runs)
    wins = sum(
        1
        for k in slow_read
        if slow_read[k] is not None and fast_read[k] is not None and slow_read[k] > fast_read[k]  # type: ignore[operator]
    )
    return {
        "steps": len(z),
        "runs": runs,
        "slowness_sorted": [round(float(v), 4) for v in np.sort(sl)],
        "slow_dims": int((sl < SLOW).sum()),
        "p90_over_p10": round(ratio, 2),
        "bimodality": round(bc, 3),
        "control": {"p90_over_p10": round(ratio_c, 2), "bimodality": round(bc_c, 3)},
        "centroid_slowest_10pct": round(float(centroid[slow_dims].mean()), 4),
        "centroid_fastest_10pct": round(float(centroid[fast_dims].mean()), 4),
        "read_slowest_10pct": slow_read,
        "read_fastest_10pct": fast_read,
        "read_sfa": sfa_read,
        "wrapping_dims": wraps(z),
        "gates": {
            "C1": (ratio > 10 or bc > 0.555) and not (ratio_c > 10 or bc_c > 0.555),
            "C2": wins >= 2,
        },
        "_order": order.tolist(),
        "_spectra": ps,
    }


def encode(jepa: str, frames: np.ndarray, device: str = "auto", batch: int = 512) -> np.ndarray:
    """The frozen encoder's layer-normed latent for every frame (frames already downsampled)."""
    import torch  # pyright: ignore[reportMissingImports]

    from automat.game.jepa import build

    F = torch.nn.functional
    ck = torch.load(jepa, map_location="cpu", weights_only=False)
    latent, ctx = ck["config"]["latent"], ck["config"].get("context", 1)
    dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    enc, _ = build(latent, ctx)
    enc(torch.zeros(1, ctx, *frames.shape[1:], dtype=torch.uint8))
    enc.load_state_dict(ck["encoder"])
    enc = enc.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i : i + batch]).to(dev)[:, None].repeat(1, ctx, 1, 1)
            out.append(F.layer_norm(enc(x), (latent,)).cpu().numpy())
    return np.concatenate(out)


def figure(res: dict[str, Any], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(res["slowness_sorted"], color="#2a6f97", lw=2)
    ax[0].axhline(SLOW, color="#888", lw=1, ls="--")
    ax[0].axhline(2.0, color="#bbb", lw=1, ls=":")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("latent dimension, slowest first")
    ax[0].set_ylabel("slowness (2 = white noise)")
    ax[0].set_title("How fast each string vibrates")
    ps = res["_spectra"][1:, res["_order"]]
    ax[1].imshow(np.log10(ps + 1e-12), aspect="auto", origin="lower", cmap="Blues")
    ax[1].set_xlabel("latent dimension, slowest first")
    ax[1].set_ylabel("frequency bin (low at bottom)")
    ax[1].set_title("Power spectrum per dimension (log)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
