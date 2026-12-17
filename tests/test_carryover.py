import numpy as np

from automat.bench.carryover import (
    carried_mask,
    choose_memories,
    episodes_even,
    pick,
    words,
)


def test_carried_words_need_a_and_not_recent():
    a = words("The dean ate a cream pie in Fordham")
    b = words("Later the dean returned. The dean smiled, and Fordham burned")
    m = carried_mask(a, b, recent=3)
    got = [w for w, x in zip(b, m, strict=True) if x]
    assert got == ["dean", "Fordham"]  # the second "dean" is within 3 words of the first


def test_pick_respects_budget_and_order():
    spans = [(0, 5), (5, 8), (8, 20)]
    assert pick(spans, [1.0, 3.0, 2.0], budget=10) == [(0, 5), (5, 8)]
    assert pick(spans, [0.0, 0.0, 9.0], budget=6) == [(8, 14)]  # cut to fit
    assert episodes_even(10, 3) == [(0, 3), (3, 7), (7, 10)]


def test_choose_memories_fit_budget():
    rng = np.random.default_rng(0)
    a = [f"w{i}" for i in range(300)]
    bits = rng.gamma(2.0, 2.0, size=300)
    bits[[50, 120, 200]] = 40
    mem = choose_memories(a, bits, budget=40)
    for text in mem.values():
        assert len([w for w in words(text) if w != "..."]) <= 40
    assert mem["recent"].endswith("w299")
