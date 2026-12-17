"""Peaks, and how often one signal's peaks land near another's.

The test in the Spec is whether peaks coincide, not whether sizes match. The tolerance is fixed
before any test split is scored and is never tuned.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import find_peaks


def pick_peaks(
    t: ArrayLike, value: ArrayLike, *, top: int | None = None, min_gap: float = 2.0
) -> NDArray[np.float64]:
    """Times of local maxima at least `min_gap` seconds apart, the `top` highest if given."""
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    if t.size < 3:
        return np.zeros(0)
    step = float(np.median(np.diff(t)))
    idx, props = find_peaks(v, distance=max(1, int(round(min_gap / step))))
    if top is not None and idx.size > top:
        order = np.argsort(v[idx])[::-1][:top]
        idx = np.sort(idx[order])
    return t[idx]


def peak_hit_rate(predicted: ArrayLike, reference: ArrayLike, tolerance: float) -> float:
    """Share of reference peaks with a predicted peak within `tolerance` seconds."""
    p = np.sort(np.asarray(predicted, dtype=np.float64))
    r = np.asarray(reference, dtype=np.float64)
    if r.size == 0:
        return float("nan")
    if p.size == 0:
        return 0.0
    pos = np.searchsorted(p, r)
    left = np.abs(r - p[np.clip(pos - 1, 0, p.size - 1)])
    right = np.abs(p[np.clip(pos, 0, p.size - 1)] - r)
    return float(np.mean(np.minimum(left, right) <= tolerance))
