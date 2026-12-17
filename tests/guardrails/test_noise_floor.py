"""Lean section 1, "Noise has a floor". Test names match the theorems in AutomatTheorems.lean."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from automat.reward import fun, raw_resolution_strokes, resolution

finite = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)
above_floor = st.floats(min_value=0, max_value=1e3, allow_nan=False, allow_infinity=False)


def jitter(floor: float, n: int) -> np.ndarray:
    """Lean's `jitter`: floor, floor+1, floor, floor+1, ..."""
    return floor + (np.arange(n) % 2).astype(float)


@given(floor=finite, gaps=st.lists(above_floor, min_size=2, max_size=200))
def test_fun_bounded_by_resolvable_surprise(floor, gaps):
    s = floor + np.asarray(gaps)
    assert resolution(s).sum() <= s[0] - floor + 1e-6


@given(floor=finite, gaps=st.lists(above_floor, min_size=1, max_size=200))
def test_noisy_tv_pays_no_fun(floor, gaps):
    s = floor + np.asarray([0.0, *gaps])  # pure noise starts at its floor
    assert resolution(s).sum() <= 1e-6


@given(floor=st.floats(min_value=0, max_value=1e3), gaps=st.lists(above_floor, max_size=200))
def test_raw_surprise_pays_the_noisy_tv(floor, gaps):
    s = floor + np.asarray(gaps, dtype=float)
    assert len(s) * floor <= s.sum() + 1e-6


@given(floor=finite, n=st.integers(min_value=0, max_value=500))
def test_jitter_earns_resolution_strokes(floor, n):
    """The hazard, reproduced: the raw positive part pays jitter one unit every two steps."""
    assert np.isclose(raw_resolution_strokes(jitter(floor, 2 * n + 1)), n)


@given(floor=finite, n=st.integers(min_value=10, max_value=500), window=st.sampled_from([2, 4, 8]))
def test_resolution_strokes_need_the_floor_first(floor, n, window):
    """The guardrail: `fun` handles the floor before the positive part, so jitter earns nothing."""
    assert fun(jitter(floor, 2 * n), floor=floor, window=window).sum() == 0.0


def test_pure_noise_earns_about_nothing():
    """Independent noise at the floor: raw strokes pay thousands of units, `fun` almost none."""
    rng = np.random.default_rng(0)
    floor = 2.0
    s = floor + np.abs(rng.normal(0, 1, 20_000))
    raw = raw_resolution_strokes(s)
    paid = fun(s, floor=floor).sum()
    assert raw > 1000
    assert paid < 0.01 * raw


def test_real_resolution_is_kept():
    """A real fall from high surprise to the floor keeps nearly all its size, despite noise."""
    rng = np.random.default_rng(1)
    floor, high = 1.0, 6.0
    s = np.concatenate([np.full(200, high), np.full(200, floor)]) + rng.normal(0, 0.2, 400)
    s = np.maximum(s, floor)
    paid = fun(s, floor=floor).sum()
    assert paid > 0.85 * (high - floor)
