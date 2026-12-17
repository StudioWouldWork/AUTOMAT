"""Learning progress: how fast prediction error is falling, per slot.

Raw surprise marks episode boundaries; learning progress is what pays as interest, so noise that
never gets more predictable (grinding random encounters) pays nothing. Same signal as the frill and
the peekaboo test in the Spec.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


def learning_progress(errors: np.ndarray, window: int) -> np.ndarray:
    """Mean error over the previous window minus mean error over the latest window.

    Positive when error is falling. NaN until there are two full windows.
    """
    e = np.asarray(errors, dtype=float)
    out = np.full(len(e), np.nan)
    if window < 1 or len(e) < 2 * window:
        return out
    c = np.concatenate([[0.0], np.cumsum(e)])
    t = np.arange(2 * window, len(e) + 1)
    recent = (c[t] - c[t - window]) / window
    older = (c[t - window] - c[t - 2 * window]) / window
    out[t - 1] = older - recent
    return out


class ProgressMeter:
    """Running learning progress for many slots at once, one error at a time."""

    def __init__(self, window: int = 50):
        self.window = window
        self._errs: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=2 * window))

    def update(self, slot: str, error: float) -> float | None:
        q = self._errs[slot]
        q.append(error)
        if len(q) < 2 * self.window:
            return None
        xs = list(q)
        return float(np.mean(xs[: self.window]) - np.mean(xs[self.window :]))
