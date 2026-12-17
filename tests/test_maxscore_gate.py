import itertools

import pytest

from automat.maxscore.gate import Gate, GateConfig, exact_match, extract, program_answer
from automat.mixer.mix import MixerConfig


def asker(cot: list[str], check: str | None = None):
    """A fake model: official-prompt replies cycle through `cot`; the check returns `check`."""
    it = itertools.cycle(cot)
    calls = {"cot": 0, "check": 0}

    def ask(prompt: str, temperature: float) -> str:
        if "solve()" in prompt:
            calls["check"] += 1
            return f"```python\ndef solve():\n    return {check}\n```" if check else "no code"
        calls["cot"] += 1
        return f"Step by step... The answer is {next(it)}."

    return ask, calls


def test_extract_and_score_match_lm_eval_examples() -> None:
    # checked against lm-eval 0.4.13's RegexFilter and exact_match (see docs/max-scores.md)
    assert extract("So the answer is $1,234.") == "$1,234."
    assert exact_match("$1,234.", "work #### 1234")
    assert extract("no number") == "[invalid]"
    assert not exact_match("5.0", "#### 5")


def test_program_answer_runs_solve() -> None:
    assert program_answer("```python\ndef solve():\n    return 3 * 6\n```") == "18"
    assert program_answer("```python\ndef solve():\n    return 2.5\n```") == "2.5"
    assert program_answer("```python\ndef solve():\n    raise ValueError\n```") is None


def test_easy_question_stops_early() -> None:
    g = Gate(GateConfig(k_max=8))
    ask, calls = asker(["7"], check="7")
    d = g.answer("q", ask)
    assert exact_match(d.answer, "#### 7") and calls["cot"] == 2 and d.calls == 3


def test_disagreement_buys_more_samples() -> None:
    g = Gate(GateConfig(k_max=8))
    ask, calls = asker(["7", "8"])
    g.answer("q", ask)
    assert calls["cot"] == 8


def test_check_can_support_but_never_add_an_answer() -> None:
    g = Gate()
    ask, _ = asker(["8"], check="7")
    assert exact_match(g.answer("q", ask).answer, "#### 8")
    ask, _ = asker(["7", "8"], check="8")
    assert exact_match(g.answer("q", ask).answer, "#### 8")  # the check breaks the tie


def test_frozen_gate_takes_no_labels() -> None:
    g = Gate()
    g.freeze()
    with pytest.raises(AssertionError):
        g.learn(["7"], None, "#### 7")


def test_a_useless_costly_check_is_dropped_on_dev() -> None:
    cfg = GateConfig(usd_per_call=0.01, mixer=MixerConfig(bits_per_usd=2000.0, min_calls=3))
    g = Gate(cfg)
    for i in range(30):
        g.learn(["7", "7"], str(100 + i), "#### 7")  # the check is always wrong
    assert not g.check_kept


def test_a_useful_check_is_kept_and_trusted() -> None:
    g = Gate(GateConfig(mixer=MixerConfig(bits_per_usd=0.0, min_calls=3)))
    for i in range(30):
        wrong = str(50 + i)
        g.learn(["7", wrong], "7", "#### 7")  # samples split, the check is right
    assert g.check_kept
    assert g.mixer.stats["check"].accuracy("gsm", 0.02) > 0.9


def test_self_memory_uses_only_its_own_answer() -> None:
    g = Gate(GateConfig(self_memory=True, self_memory_at=0.5))
    g.freeze()
    before = g.mixer.stats["cot"].calls
    ask, _ = asker(["7"], check="7")
    g.answer("q", ask)
    assert g.mixer.stats["cot"].calls > before  # it learned, with no label passed in
