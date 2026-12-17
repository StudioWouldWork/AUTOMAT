import numpy as np

from automat.bench.recall import (
    StoryRecall,
    co_recall,
    cuts_to_pairs,
    onset_values,
    recall_matrix,
    recall_sentences,
    score_curve,
    score_cuts,
)
from automat.surprise.base import Trace


def test_recall_sentences_joins_fragments():
    assert recall_sentences("He left. Then. She cried a lot!\nThe end came soon.") == [
        "He left. Then.",
        "She cried a lot!",
        "The end came soon.",
    ]


def test_recall_matrix_uses_per_sentence_threshold():
    story = np.eye(3, dtype=np.float32)
    own = [np.array([[1, 0, 0]], dtype=np.float32), np.array([[0, 0.5, 0.5]], dtype=np.float32)]
    other = [np.array([[0, 0, 0.6]], dtype=np.float32)] * 5
    r, thr = recall_matrix(story, own, other)
    assert np.allclose(thr, [0, 0, 0.6])
    assert r.tolist() == [[True, False, False], [False, True, False]]


def test_co_recall_and_cut_pairs():
    r = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=bool)
    c = co_recall(r)
    assert np.allclose(c, [1, -1, 1])
    onsets = np.array([0.0, 5.0, 10.0, 15.0])
    assert cuts_to_pairs(np.array([9.0]), onsets).tolist() == [False, True, False]


def test_onset_values_window():
    tr = Trace("c", "m", "1", "audio", "bits", np.array([1.0, 2.0, 5.0]), np.array([1.0, 3.0, 2.0]))
    assert onset_values(tr, np.array([1.5, 10.0])).tolist() == [3.0, 1.0]


def _story(n=60, p=80, seed=0):
    # episodes of 3 to 9 sentences; each person recalls whole episodes
    rng = np.random.default_rng(seed)
    ep = np.repeat(np.arange(n), rng.integers(3, 10, size=n))[:n]
    keep = rng.random((p, ep.max() + 1)) < 0.5
    recalled = keep[:, ep] & (rng.random((p, n)) < 0.9)
    return StoryRecall("s", np.arange(n, dtype=np.float64) * 5.0, np.full(n, 10.0), recalled), ep


def test_curve_and_cuts_find_planted_episodes():
    s, ep = _story()
    starts = np.r_[True, ep[1:] != ep[:-1]]
    score, _ = score_curve("m", starts.astype(float), s)
    assert score.brk > 0.3 and score.brk_p < 0.01
    cut = score_cuts("m", s.onsets[starts][1:], s)
    assert cut.within > cut.across and cut.p < 0.01


def test_resume_rate_counts_jumps():
    from automat.bench.recall import resume_rate

    order = np.array([[0, 1, 1, 2, 5, 6], [3, 4, 0, -1, -1, -1]])
    rate, arrivals = resume_rate(order, 7)
    assert arrivals.tolist() == [2, 1, 1, 1, 1, 1, 1]
    assert rate[0] == 1.0 and rate[1] == 0.0 and rate[5] == 1.0 and rate[4] == 0.0
