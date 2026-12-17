from pathlib import Path

import numpy as np

from automat.bench.film import (
    Word,
    agreement,
    episodes,
    match_f1,
    per_second,
    srt_words,
    union_cuts,
    vote_cuts,
    words_in,
)


def test_srt_words(tmp_path: Path) -> None:
    p = tmp_path / "a.srt"
    p.write_text(
        "1\r\n00:00:01,000 --> 00:00:03,000\r\nHi <i>there</i>\r\n\r\n"
        "2\r\n00:00:04,000 --> 00:00:05,000\r\nok\r\n"
    )
    ws = srt_words(p)
    assert [w.text for w in ws] == ["Hi", "there", "ok"]
    assert ws[0].start == 1.0 and abs(ws[1].end - 3.0) < 1e-9
    assert ws[0].end < ws[1].end  # split by length inside the cue
    assert (ws[2].start, ws[2].end) == (4.0, 5.0)


def test_per_second_assigns_by_word_end() -> None:
    grid = np.array([1.0, 2.0, 3.0])
    ws = [Word("a", 0.2, 0.9), Word("b", 1.1, 2.0), Word("c", 2.1, 2.5)]
    assert per_second(ws, [1.0, 2.0, 4.0], grid).tolist() == [1.0, 2.0, 4.0]


def test_union_and_vote() -> None:
    a, b, c = np.array([10, 30]), np.array([11, 50]), np.array([70])
    assert union_cuts([a, b, c], merge=3).tolist() == [10, 30, 50, 70]
    assert vote_cuts([a, b, c], tolerance=2).tolist() == [10]


def test_match_f1_and_null() -> None:
    a = np.array([10, 40, 80])
    assert match_f1(a, a) == 1.0
    assert match_f1(a, np.array([12, 90])) == 2 * (1 / 3 * 1 / 2) / (1 / 3 + 1 / 2)
    f1, null, p = agreement(a, a, n=200, shifts=200)
    assert f1 == 1.0 and null < 0.5 and p < 0.05


def test_episodes_and_words_in() -> None:
    assert episodes(np.array([3, 7, 20]), 2, 10) == [(2, 3), (3, 7), (7, 10)]
    grid = np.arange(1.0, 11.0)  # unit k ends at k + 1 s
    ws = [Word("a", 0, 2.5), Word("b", 3, 4.0), Word("c", 5, 9.5)]
    assert words_in(ws, grid, (2, 4)) == [0, 1]  # (2 s, 4 s]
    assert words_in(ws, grid, (4, 10)) == [2]
