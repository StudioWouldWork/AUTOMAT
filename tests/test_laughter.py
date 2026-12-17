"""The model-free parts of the laughter bench: readers, word bits, features, AUC."""

import math

import numpy as np

from automat.bench.laughter import (
    auc,
    features,
    lines_from_words,
    read_standup4ai_csv,
    ted_lines,
    word_bits_from_tokens,
)
from automat.data import Word


def test_lines_split_at_punctuation_and_carry_the_laugh():
    words = [
        Word(text=t, t_start=i, t_end=i + 0.5, laugh_after=t == "boyfriend.")
        for i, t in enumerate(["Hi,", "there.", "I", "have", "a", "boyfriend.", "He's", "real"])
    ]
    lines = lines_from_words(words)
    assert [ln.text for ln in lines] == ["Hi, there.", "I have a boyfriend.", "He's real"]
    assert [ln.laugh for ln in lines] == [False, True, False]


def test_unpunctuated_runs_are_cut():
    words = [Word(text="la", t_start=i, t_end=i + 1) for i in range(130)]
    assert [len(ln.words) for ln in lines_from_words(words, max_words=60)] == [60, 60, 10]


def test_standup4ai_b_and_u_mark_the_word_before_the_laugh(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(
        "text,timestamp,label\n"
        'A,"[0.0, 0.1]",O\nboyfriend.,"[0.2, 0.5]",B\nThank,"[0.6, 0.7]",L\n'
        'you.,"[0.8, 0.9]",O\nOk.,"[1.0, 1.1]",U\n'
    )
    s = read_standup4ai_csv(p)
    assert [ln.laugh for ln in s.lines] == [True, False, True]


def test_ted_laughter_marks_the_sentence_before_it():
    t = "Good morning. How are you?(Laughter)It's been great.So I left. (Applause) Bye."
    assert ted_lines(t) == [
        ("Good morning.", False),
        ("How are you?", True),
        ("It's been great.", False),
        ("So I left.", False),
        ("Bye.", False),
    ]


def test_token_bits_sum_into_words():
    bits = np.array([np.nan, 1.0, 2.0, 3.0, 4.0])
    out = word_bits_from_tokens(bits, [0, 0, 1, -1, 1], 3)
    assert out[0] == 1.0 and out[1] == 6.0 and math.isnan(out[2])


def test_features_line_up_with_lines():
    words = [
        Word(text=t, t_start=i, t_end=i + 0.5, laugh_after=t == "c.")
        for i, t in enumerate(["a", "b.", "c.", "d", "e", "f.", "g."])
    ]
    from automat.data import Session

    s = Session(id="s", show="s", genre="standup", source="t", lines=lines_from_words(words))
    wb = np.array([1.0, 2.0, 9.0, 1.0, 1.0, 1.0, 3.0])
    alone = [np.array([2.0, 2.0]), np.array([10.0]), np.array([1.0, 1.0, 4.0]), np.array([3.0])]
    rows = features(s, wb, alone, after_words=2, fun_window=1)
    assert [r.laugh for r in rows] == [False, True, False, False]
    r = rows[1].values
    assert r["s_mean"] == 9.0 and r["s_last"] == 9.0 and r["a_mean"] == 10.0
    assert r["gain"] == 1.0
    assert r["drop_after"] == 9.0 - 1.0
    assert rows[2].values["hist"] == 0.5  # one of the two lines before it laughed
    assert rows[0].values["pos"] == 0.0 and rows[3].values["pos"] == 1.0


def test_auc():
    y = np.array([False, False, True, True])
    assert auc(y, np.array([0.0, 1.0, 2.0, 3.0])) == 1.0
    assert auc(y, np.array([3.0, 2.0, 1.0, 0.0])) == 0.0
    assert auc(y, np.array([1.0, 1.0, 1.0, 1.0])) == 0.5
