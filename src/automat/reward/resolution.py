"""Fun as resolved surprise, with the noise floor handled first.

`surprise[n]` is expected surprise about one slot at step n (bits). Resolution at n is
`surprise[n] - surprise[n+1]`.

Lean, section 1:
- fun_bounded_by_resolvable_surprise / noisy_tv_pays_no_fun: signed resolution telescopes, so its
  total is at most surprise[0] - floor, and never positive for pure noise starting at its floor.
- resolution_strokes_need_the_floor_first: the positive part of resolution taken on a raw signal
  is paid by jitter forever. So `fun` smooths, subtracts the floor and skips drops inside the noise
  band *before* it takes the positive part. `raw_resolution_strokes` exists only to show the hazard.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _as_array(x: ArrayLike) -> Array:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("expected a 1-D signal")
    return a


def resolution(surprise: ArrayLike) -> Array:
    """Signed resolution per step: surprise[n] - surprise[n+1]. Length n-1."""
    s = _as_array(surprise)
    return s[:-1] - s[1:]


def raw_resolution_strokes(surprise: ArrayLike) -> float:
    """Sum of the positive part of raw resolution. Unsafe as a reward: jitter farms it."""
    return float(np.maximum(resolution(surprise), 0.0).sum())


def noise_scale(surprise: ArrayLike) -> float:
    """Robust estimate of the per-step noise standard deviation.

    Uses the median absolute deviation of first differences: for independent noise of standard
    deviation sigma, differences have deviation sigma * sqrt(2). Smooth trends barely move it.
    """
    d = np.diff(_as_array(surprise))
    if d.size == 0:
        return 0.0
    mad = float(np.median(np.abs(d - np.median(d))))
    if mad > 0:
        return mad / (0.6745 * np.sqrt(2.0))
    # MAD is zero for flat signals and for two-level ones (a square wave); fall back to the spread.
    return float(np.std(d)) / np.sqrt(2.0)


def _causal_mean(s: Array, window: int) -> Array:
    """Mean of the last `window` values, for every step that has a full window."""
    return np.convolve(s, np.full(window, 1.0 / window), mode="valid")


def fun(
    surprise: ArrayLike,
    floor: float | ArrayLike = 0.0,
    *,
    window: int = 8,
    band: float = 3.0,
) -> Array:
    """Per-step fun: drops in surprise that are real, not noise.

    1. Smooth causally over `window` steps (past only).
    2. Subtract the noise floor and clip at zero: surprise at or below the floor is unresolvable.
    3. Take a drop only when it exceeds `band` noise deviations of the smoothed signal's step.
    4. Only then take the positive part.

    Returns one value per step with a full window, minus one (aligned to the end of each drop).
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    s = _as_array(surprise)
    if s.size <= window:
        return np.zeros(0)
    smooth = _causal_mean(s, window)
    floor_arr = np.broadcast_to(np.asarray(floor, dtype=np.float64), s.shape)
    floor_smooth = _causal_mean(floor_arr, window)
    excess = np.maximum(smooth - floor_smooth, 0.0)
    drops = excess[:-1] - excess[1:]
    # one step of a w-window mean of noise moves by (x_new - x_old) / w: deviation sqrt(2) sigma / w
    threshold = band * np.sqrt(2.0) * noise_scale(s) / window
    # rounding in the smoothing is never paid as fun
    threshold = max(threshold, 1e-9 * (1.0 + float(np.max(np.abs(s)))))
    return np.where(drops > threshold, drops, 0.0)
