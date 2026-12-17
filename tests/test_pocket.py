"""The pocket learner: the laws hold on the numbers it computes."""

import numpy as np

from automat.pocket import INSTRUMENTS, NOISE, SECTIONS, simulate


def test_the_ledger_balances_every_bar() -> None:
    st = simulate()
    for now, nxt in zip(st, st[1:], strict=False):
        expect = now.uncertainty - now.learned + now.forgotten + nxt.created
        assert np.isclose(nxt.uncertainty, expect, atol=1e-6)


def test_noise_never_becomes_a_rule() -> None:
    for s in simulate():
        if SECTIONS[s.section].noise:
            assert not s.kept[NOISE]


def test_the_one_is_learned_first() -> None:
    st = simulate()
    hat = INSTRUMENTS.index("hat")
    # the hat hits on the one and on beat two; after a bar the one surprises less
    assert st[1].cell_surprise[hat, 0] < st[1].cell_surprise[hat, 4]


def test_the_song_ends_in_the_pocket_with_a_flip() -> None:
    st = simulate()
    assert st[-1].flip
    assert SECTIONS[st[-1].section].name == "outro"
    assert abs(st[-1].phase) < 0.1
    assert abs(st[0].phase) > 2


def test_boredom_moves_the_song_on() -> None:
    st = simulate()
    called = [s for s in st if s.flip and s.pressure >= 3]
    assert called  # at least one section ends because the learner called the change
