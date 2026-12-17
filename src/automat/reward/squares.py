"""The four squares after a shared surprise (Theory: Other minds).

Lean, section 3: every_moment_has_a_square, squares_never_overlap, exactly_one_square and
landed_together_stays_landed. A signal exactly at its bar counts as resolved.
"""

from __future__ import annotations

import math
from enum import Enum


class Square(Enum):
    LANDED_TOGETHER = "landedTogether"  # both resolved: the shared laugh
    TELL = "tell"  # AUTOMAT only: hand the compression over
    ASK = "ask"  # the guest only: receive it
    STILL_OPEN = "stillOpen"  # neither


def means(square: Square, my_bar: float, their_bar: float, mine: float, theirs: float) -> bool:
    """What each square says about the two signals (Square.means in Lean)."""
    i_resolved = my_bar <= mine
    they_resolved = their_bar <= theirs
    return {
        Square.LANDED_TOGETHER: i_resolved and they_resolved,
        Square.TELL: i_resolved and not they_resolved,
        Square.ASK: not i_resolved and they_resolved,
        Square.STILL_OPEN: not i_resolved and not they_resolved,
    }[square]


def read_the_room(my_bar: float, their_bar: float, mine: float, theirs: float) -> Square:
    """readTheRoom in Lean, branch for branch. NaN has no square, so it is refused."""
    if any(math.isnan(x) for x in (my_bar, their_bar, mine, theirs)):
        raise ValueError("read_the_room needs real numbers, got NaN")
    if my_bar <= mine:
        return Square.LANDED_TOGETHER if their_bar <= theirs else Square.TELL
    return Square.ASK if their_bar <= theirs else Square.STILL_OPEN
