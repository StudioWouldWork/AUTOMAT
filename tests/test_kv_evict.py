import numpy as np
import pytest

from automat.bench.kv_evict import (
    LayerBook,
    choose_keep,
    long_range_repeats,
    near_boundary,
    plan,
    slot_scores,
)


def test_choose_keep_keeps_everything_that_fits():
    assert choose_keep(np.arange(5.0), 8).tolist() == [0, 1, 2, 3, 4]


def test_choose_keep_sinks_recent_then_best():
    score = np.array([0, 0, 9, 1, 8, 2, 0, 0], dtype=float)
    keep = choose_keep(score, 5, sinks=1, recent=2)
    assert keep.tolist() == [0, 2, 4, 6, 7]
    assert len(keep) == 5


def test_choose_keep_refuses_impossible_split():
    with pytest.raises(ValueError):
        choose_keep(np.zeros(10), 3, sinks=2, recent=2)


def test_recent_policy_is_a_sliding_window():
    book = LayerBook()
    book.append(np.arange(10))
    s, r = plan("recent", 6, 2, 0.5)
    keep = choose_keep(
        slot_scores("recent", book, np.zeros(10), np.random.default_rng(0)), 6, sinks=s, recent=r
    )
    assert keep.tolist() == [0, 1, 6, 7, 8, 9]


def test_surprise_keeps_surprising_positions():
    book = LayerBook()
    book.append(np.arange(10))
    bits = np.zeros(10)
    bits[3] = 9.0
    s, r = plan("surprise", 6, 2, 0.5)  # 2 sinks, 2 recent, 2 by score
    keep = choose_keep(
        slot_scores("surprise", book, bits, np.random.default_rng(0)), 6, sinks=s, recent=r
    )
    assert 3 in keep.tolist()


def test_ledger_drops_a_surprise_nobody_uses():
    book = LayerBook()
    book.append(np.arange(4))
    bits = np.array([1.0, 9.0, 1.0, 1.0])
    book.add_attention(np.array([0.0, 0.0, 5.0, 0.0]), decay=0.9)
    led = slot_scores("ledger", book, bits, np.random.default_rng(0))
    assert led[2] >= led[1]  # used beats merely surprising when ranks tie


def test_book_keep_stays_aligned():
    book = LayerBook()
    book.append(np.arange(5))
    book.add_attention(np.arange(5.0), decay=0.5)
    book.keep(np.array([0, 3]))
    assert book.pos.tolist() == [0, 3]
    assert book.attn_total.tolist() == [0.0, 3.0]


def test_long_range_repeats():
    ids = np.array([7, 1, 2, 3, 7, 7])
    pieces = ["word"] * 6
    out = long_range_repeats(ids, pieces, min_gap=3)
    assert out.tolist() == [False, False, False, False, True, False]


def test_near_boundary():
    assert near_boundary(np.array([1.0, 5.0, 9.5]), np.array([10.0]), 1.0).tolist() == [
        False,
        False,
        True,
    ]
