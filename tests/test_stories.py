"""Story readers, human boundary consensus, and segmentation scoring, on small made-up data."""

import numpy as np

from automat.bench.segmentation import on_grid, score_trace
from automat.data.stories import (
    TimedWord,
    agreement_curve,
    align_transcript,
    consensus_boundaries,
    read_textgrid_words,
    sentence_lines,
)
from automat.surprise import Trace


def test_align_keeps_transcript_text_and_aligner_times():
    timed = [
        TimedWord("i", 1.0, 1.2),
        TimedWord("um", 1.2, 1.5),  # filler: dropped
        TimedWord("was", 1.5, 1.7),
        TimedWord("hard", 1.7, 1.9),
        TimedWord("boiled", 1.9, 2.3),
        TimedWord("then", 3.0, 3.2),
    ]
    words = align_transcript("I was hard-boiled. Then", timed)
    assert [w.text for w in words] == ["I", "was", "hard-boiled.", "Then"]
    assert (words[0].t_start, words[1].t_start) == (1.0, 1.5)
    assert (words[2].t_start, words[2].t_end) == (1.7, 2.3)  # spans both aligner words
    lines = sentence_lines(words)
    assert [ln.text for ln in lines] == ["I was hard-boiled.", "Then"]
    assert lines[1].t_start == 3.0


def test_untimed_words_fall_between_neighbours():
    words = align_transcript("a zzz b", [TimedWord("a", 0, 1), TimedWord("b", 2, 3)])
    assert words[1].t_start == 1.0 and words[1].t_end == 2.0


def test_textgrid_word_tier(tmp_path):
    p = tmp_path / "x.TextGrid"
    p.write_text(
        'File type = "ooTextFile short"\n"TextGrid"\n\n0\n2\n<exists>\n1\n'
        '"IntervalTier"\n"word"\n0\n2\n3\n0\n0.5\n"sp"\n0.5\n1.0\n"HELLO"\n1.0\n2\n"THERE"\n'
    )
    assert read_textgrid_words(p) == [TimedWord("HELLO", 0.5, 1.0), TimedWord("THERE", 1.0, 2.0)]


def presses(n=50, seconds=60, at=(10.0, 30.0, 50.0), share=0.8, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, seconds * 1000), dtype=np.uint8)
    for i in range(n):
        for b in at:
            if rng.random() < share:
                s = int((b + rng.normal(0, 0.5)) * 1000)
                x[i, s : s + 999] = 1
        s = int(rng.uniform(0, seconds - 1) * 1000)  # one stray press each
        x[i, s : s + 999] = 1
    return x


def test_consensus_finds_the_shared_boundaries():
    x = presses()
    b = consensus_boundaries(x, n_perm=200)
    assert len(b) == 3
    np.testing.assert_allclose(b, [10, 30, 50], atol=1.5)
    agree = agreement_curve(x)
    assert agree.shape == (60,)
    assert agree[10] > 0.5 > agree[20]


def test_a_curve_that_peaks_at_boundaries_scores_and_a_flat_one_does_not():
    x = presses(seconds=120, at=(15.0, 40.0, 70.0, 100.0))
    agree, bounds = agreement_curve(x), np.array([15.0, 40.0, 70.0, 100.0])
    t = np.arange(0, 120, 0.5)
    good = np.exp(-((t[:, None] - bounds[None, :]) ** 2) / 2).sum(axis=1)
    s = score_trace(
        Trace("c", "good", "1", "text", "bits", t, good), agree, bounds, start=5, end=115
    )
    assert s.hit == 1.0 and s.hit_p < 0.05 and s.rho > 0.3 and s.rho_p < 0.05
    flat = np.random.default_rng(1).normal(size=t.size)
    s = score_trace(
        Trace("c", "noise", "1", "text", "bits", t, flat), agree, bounds, start=5, end=115
    )
    assert s.hit_p > 0.05


def test_grid_takes_the_bin_maximum_and_fills_gaps():
    tr = Trace(
        "c", "m", "1", "text", "seconds", np.array([0.2, 0.7, 2.5]), np.array([1.0, 3.0, 2.0])
    )
    np.testing.assert_allclose(on_grid(tr, 0, 3), [3.0, 1.0, 2.0])


def test_pause_baseline_is_the_gap_before_each_word():
    from automat.data import Session
    from automat.surprise import Clip, create

    words = align_transcript(
        "One two. Three", [TimedWord("one", 0, 1), TimedWord("two", 1, 2), TimedWord("three", 4, 5)]
    )
    s = Session(id="s", show="s", genre="other", source="t", lines=sentence_lines(words))
    tr = create("pause").trace(Clip("s", session=s))
    assert tr.unit == "seconds"
    np.testing.assert_allclose(tr.t, [1.0, 4.0])
    np.testing.assert_allclose(tr.value, [0.0, 2.0])


def test_emllm_rule_cuts_at_values_far_above_their_past():
    from automat.bench.segmentation import emllm_boundaries, score_boundaries

    v = np.ones(60) + 0.1 * np.random.default_rng(0).normal(size=60)
    v[[20, 23, 45]] = 5.0  # 23 is within the minimum gap of 20
    assert emllm_boundaries(v, gamma=3.0, window=30, min_gap=8).tolist() == [20, 45]
    s = score_boundaries("m", np.array([10.0, 30.0, 52.0]), np.array([10.5, 31.0]), start=0, end=60)
    assert (s.recall, round(s.precision, 2), s.n_predicted) == (1.0, 0.67, 3)
