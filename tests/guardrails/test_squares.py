"""Lean section 3, "Every moment lands in exactly one square"."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from automat.reward import Square, means, read_the_room

real = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@given(real, real, real, real)
def test_every_moment_has_a_square(my_bar, their_bar, mine, theirs):
    s = read_the_room(my_bar, their_bar, mine, theirs)
    assert means(s, my_bar, their_bar, mine, theirs)


@given(real, real, real, real)
def test_squares_never_overlap(my_bar, their_bar, mine, theirs):
    for s in Square:
        if means(s, my_bar, their_bar, mine, theirs):
            assert s is read_the_room(my_bar, their_bar, mine, theirs)


@given(real, real, real, real)
def test_exactly_one_square(my_bar, their_bar, mine, theirs):
    assert sum(means(s, my_bar, their_bar, mine, theirs) for s in Square) == 1


@given(real, real, real, real, st.floats(0, 1e6), st.floats(0, 1e6))
def test_landed_together_stays_landed(my_bar, their_bar, mine, theirs, dm, dt):
    if read_the_room(my_bar, their_bar, mine, theirs) is Square.LANDED_TOGETHER:
        assert read_the_room(my_bar, their_bar, mine + dm, theirs + dt) is Square.LANDED_TOGETHER


def test_at_the_bar_counts_as_resolved():
    assert read_the_room(1.0, 1.0, 1.0, 1.0) is Square.LANDED_TOGETHER
    assert read_the_room(1.0, 1.0, 1.0, 0.999) is Square.TELL
    assert read_the_room(1.0, 1.0, 0.999, 1.0) is Square.ASK


def test_nan_is_refused():
    with pytest.raises(ValueError):
        read_the_room(1.0, 1.0, float("nan"), 0.0)
