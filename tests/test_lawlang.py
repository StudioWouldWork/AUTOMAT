"""The law language: only well-formed terms, and a duplex loop that goes quiet."""

import math

import pytest

from automat.lawlang import TERMS, LanguageError, Party, Term, duplex, format_term, parse


def views(phi: float, n: float, start: float) -> dict[str, dict[str, float]]:
    return {
        "surprise": {"start": start, "floor": 1.0},
        "keep": {"n": n, "saved": 1.0, "upkeep": 3.0, "floor": 1.0},
        "phase": {"phi": phi, "a": 1.0, "b": 0.1},
    }


def test_every_term_names_a_theorem() -> None:
    for spec in TERMS.values():
        assert spec.theorems
        assert spec.params


def test_parse_round_trips() -> None:
    t = parse("keep(n=6, saved=1, upkeep=3, floor=1)")
    assert t == parse(format_term(t))
    assert t.reading().startswith("kept")


def test_words_outside_the_language_are_refused() -> None:
    with pytest.raises(LanguageError):
        parse("hello(x=1)")
    with pytest.raises(LanguageError):
        parse("keep(n=6, saved=1, upkeep=3)")  # missing floor
    with pytest.raises(LanguageError):
        parse("keep(n=6, saved=1, upkeep=3, floor=1, mood=2)")


def test_hypotheses_are_type_checks() -> None:
    # fun_bounded_by_resolvable_surprise assumes surprise never starts below its floor
    with pytest.raises(LanguageError):
        Term.make("surprise", start=0.5, floor=1.0)
    # pattern_nucleates_iff assumes saved > 0
    with pytest.raises(LanguageError):
        Term.make("keep", n=3, saved=0, upkeep=1, floor=0)


def test_defaults_let_a_speaker_say_only_what_changed() -> None:
    t = parse("phase(phi=0.5)", defaults={"phase": {"phi": 0.0, "a": 1.0, "b": 0.1}})
    assert t.as_dict() == {"phi": 0.5, "a": 1.0, "b": 0.1}


def test_two_learners_reach_silence() -> None:
    a = Party("A", views(phi=-2.0, n=1.0, start=4.0), rate=0.5)
    b = Party("B", views(phi=2.0, n=8.0, start=2.0), rate=0.5)
    turns = duplex(a, b, tol=0.02, max_turns=80)
    assert [t.words for t in turns[-2:]] == [0, 0]  # grounded: no words needed
    words = [t.words for t in turns]
    assert words[0] > 0
    # messages never grow once both have spoken
    assert all(x >= y for x, y in zip(words[1:], words[2:], strict=False))
    # and they agree, to within the tolerance
    for name, args in a.view.items():
        for k, v in args.items():
            scale = TERMS[name].param(k).scale
            assert abs(v - b.view[name][k]) / scale <= 0.04


def test_two_non_learners_talk_forever() -> None:
    a = Party("A", views(phi=-2.0, n=1.0, start=4.0), rate=0.0)
    b = Party("B", views(phi=2.0, n=8.0, start=2.0), rate=0.0)
    turns = duplex(a, b, max_turns=40)
    assert len(turns) == 40
    assert all(t.words > 0 for t in turns)  # stuck: words without end


def test_a_learner_grounds_to_a_teacher_who_does_not_move() -> None:
    teacher = views(phi=1.0, n=7.0, start=3.0)
    a = Party("A", views(phi=-2.0, n=1.0, start=4.0), rate=0.6)
    b = Party("B", {k: dict(v) for k, v in teacher.items()}, rate=0.0)
    duplex(a, b, max_turns=80)
    assert b.view == teacher
    assert math.isclose(a.view["phase"]["phi"], 1.0, abs_tol=0.2)


def test_new_terms_read_their_theorems() -> None:
    assert Term.make("target", gap=2, c=0.5, steps=4, eps=0.1).reading().startswith("flip")
    assert Term.make("target", gap=0, c=0.5, steps=4, eps=0.1).reading().startswith("stay")
    assert "balance point exists" in Term.make("stall", far=1, near=-1).reading()
    assert "does not help" in parse("workspace(capacity=8, mine=4, r_me=0.5, r_them=1)").reading()
    with pytest.raises(LanguageError):
        Term.make("workspace", capacity=4, mine=6, r_me=1, r_them=1)
