"""The model-free parts of the text backend: layout, alignment, windows, and a fake scorer."""

import math

import numpy as np
import pytest

from automat.data import Line, Session, Word
from automat.surprise import Clip, available
from automat.surprise.text_lm import (
    CausalLM,
    layout,
    surprisal,
    token_words,
    windows,
)


class WhitespaceTokenizer:
    """Splits on spaces like a real fast tokenizer, with offsets and a leading-space convention."""

    bos_token_id = 0

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        import re

        pieces = [(m.start(), m.end()) for m in re.finditer(r"\S+|\n", text)]
        self.vocab = {}
        ids = [self.vocab.setdefault(text[a:b], len(self.vocab) + 1) for a, b in pieces]
        self.inv = {v: k for k, v in self.vocab.items()} | {0: "<s>"}
        return {"input_ids": ids, "offset_mapping": pieces}

    def convert_ids_to_tokens(self, ids):
        return [self.inv[i] for i in ids]


def session() -> Session:
    return Session(
        id="s",
        show="x",
        genre="standup",
        source="test",
        lines=[
            Line(
                t_start=1.0,
                speaker="COMIC",
                text="put a frill",
                words=[
                    Word(text=w, t_start=1.0 + i, t_end=1.5 + i)
                    for i, w in enumerate(["put", "a", "frill"])
                ],
            ),
            Line(t_start=10.0, t_end=12.0, speaker="COMIC", text="on it", laugh=True),
        ],
    )


def test_layout_keeps_word_times():
    text, spans = layout(session())
    assert text == "COMIC: put a frill\nCOMIC: on it\n"
    assert [s.text for s in spans] == ["put", "a", "frill", "on", "it"]
    assert [text[s.start : s.end] for s in spans] == ["put", "a", "frill", "on", "it"]
    assert spans[2].t_start == 3.0
    assert spans[3].t_start == 10.0 and spans[4].t_start == 11.0  # spread over the line


def test_token_words_skips_speakers_and_handles_leading_space():
    text, spans = layout(session())
    # a token " put" starting on the space before the word
    a = text.index("put") - 1
    assert token_words([(0, 6), (a, a + 4), (a + 4, a + 6)], spans) == [-1, 0, 1]


@pytest.mark.parametrize(
    "n,ctx,stride", [(1, 4, 2), (2, 4, 2), (10, 4, 2), (10, 4, 3), (37, 8, 3), (37, 8, 7)]
)
def test_windows_score_every_token_once(n, ctx, stride):
    scored = []
    for start, end, first in windows(n, ctx, stride):
        assert end - start <= ctx and start < first <= end
        scored += list(range(first, end))
    assert scored == list(range(1, n))


def test_windows_refuse_a_stride_with_no_context():
    with pytest.raises(ValueError):
        windows(10, 4, 4)


def test_surprisal_matches_a_single_pass():
    rng = np.random.default_rng(0)
    table = rng.uniform(0.01, 1, size=50)

    def score(ids):  # log p depends only on the token, so windows can't change it
        return np.log(table[np.asarray(ids[1:])])

    ids = list(rng.integers(0, 50, size=40))
    windowed = surprisal(ids, score, max_context=8, stride=3)
    single = surprisal(ids, score, max_context=100, stride=99)
    assert math.isnan(windowed[0]) and np.allclose(windowed[1:], single[1:])
    assert np.allclose(single[1:], -np.log2(table[ids[1:]]))


def test_trace_with_fake_model():
    lm = CausalLM(model_id="fake/model", per="word")
    tok = WhitespaceTokenizer()

    def score(ids):
        return np.full(len(ids) - 1, np.log(0.5))  # one bit per token

    tr = lm.trace_with(Clip(id="c", session=session()), tok, score)
    assert tr.model == "model" and tr.unit == "bits" and tr.modality == "text"
    assert tr.label == ["put", "a", "frill", "on", "it"]
    assert np.allclose(tr.value, 1.0) and np.allclose(tr.t, [1.0, 2.0, 3.0, 10.0, 11.0])


def test_registry_lists_the_gpu_backends_without_importing_torch():
    assert {"causal-lm", "minicpm-o", "loudness", "foote"} <= set(available())


def test_minicpm_is_pinned_to_a_commit():
    from automat.surprise.minicpm import MINICPM_REVISION, MiniCPMo

    assert len(MINICPM_REVISION) == 40 and MiniCPMo().revision == MINICPM_REVISION
