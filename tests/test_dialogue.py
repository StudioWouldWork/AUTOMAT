"""The dialogue experiment on the CPU: fake agents for each regime, and the model-free HF parts."""

import csv
import json
import math
import random
import re

import numpy as np
import pytest

from automat.cli import main
from automat.dialogue import Msg, analyse, run_dialogue
from automat.dialogue.analysis import fit_gain, similarity
from automat.dialogue.hf import clean_reply, message_bits, render
from automat.dialogue.loop import FLIP_NOTE, Setup, Turn, view_for
from automat.dialogue.run import Plan, run_plan

WORDS = [
    "river",
    "lantern",
    "copper",
    "orbit",
    "meadow",
    "signal",
    "harbor",
    "violet",
    "engine",
    "puzzle",
    "cedar",
    "thunder",
    "glacier",
    "mosaic",
    "falcon",
    "quartz",
    "velvet",
    "canyon",
    "ember",
    "tide",
    "whistle",
    "marble",
    "compass",
    "sparrow",
]


class Fake:
    """Surprise is high for text unlike anything in view, low for repeats."""

    def __init__(self, name, speak):
        self.name = name
        self.speak = speak

    def reply(self, view):
        return self.speak(view)

    def surprisal(self, view, message):
        seen = max((similarity(message, m.content) for m in view if m.role != "system"), default=0)
        return np.full(max(1, len(message.split())), 0.2 + 6.0 * (1 - seen))


def echo(view):
    return [m for m in view if m.role == "user"][-1].content


def own_line(lines):
    state = {"i": 0}

    def speak(view):
        state["i"] += 1
        return lines[state["i"] % len(lines)]

    return speak


def novel(seed):
    rng = random.Random(seed)
    return lambda view: " ".join(rng.choice(WORDS) for _ in range(12)) + "."


# --- the loop ---


def test_views_alternate_and_start_on_a_user_turn():
    t = [Turn(i, "AB"[i % 2], f"line {i}", []) for i in range(5)]
    setup = Setup(opener="hi", system_a="sys")
    a = view_for("A", t, setup)
    assert [m.role for m in a] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert a[1].content == "hi"
    b = view_for("B", t, setup)
    assert [m.role for m in b] == ["user", "assistant", "user", "assistant", "user"]
    trimmed = view_for("B", t, Setup(memory=2))  # lines 3 (B) and 4 (A): B's own line dropped
    assert [m.content for m in trimmed] == ["line 4"]
    assert view_for("A", t, Setup(memory=2))[0].content == "line 3"  # starts on B's line


def test_flip_note_goes_in_the_system_prompt():
    v = view_for("A", [], Setup(system_a="be kind"), flip=True)
    assert v[0].role == "system" and v[0].content.endswith(FLIP_NOTE)


def test_listener_scores_every_message():
    t = run_dialogue(Fake("a", novel(1)), Fake("b", novel(2)), 6)
    assert [x.speaker for x in t] == list("ABABAB")
    assert all(len(x.bits) == len(x.text.split()) for x in t)


# --- the regimes ---


def test_echo_freezes_into_consensus():
    t = run_dialogue(Fake("a", novel(0)), Fake("b", echo), 30)
    v = analyse(t)
    # B copies A, A keeps talking: not frozen. Both echoing is.
    assert v.regime != "frozen-echo"
    t = run_dialogue(Fake("a", echo), Fake("b", echo), 30, Setup(opener="nice to meet you"))
    v = analyse(t)
    assert v.regime == "frozen-echo" and v.period == 1 and v.froze_at == 1


def test_each_repeating_its_own_line_is_a_frozen_loop():
    a = Fake("a", own_line(["I like the sea.", "The sea is wide."]))
    b = Fake("b", own_line(["Mountains are tall and cold."]))
    v = analyse(run_dialogue(a, b, 40))
    assert v.regime == "frozen-loop"
    assert v.period in (2, 4)
    assert v.surprise_tail < v.surprise_head


def test_fresh_lines_are_lively():
    v = analyse(run_dialogue(Fake("a", novel(3)), Fake("b", novel(4)), 40))
    assert v.regime == "lively"
    assert v.repetition_tail < 0.8


def _turns(bits, texts=None):
    texts = texts or [" ".join(random.Random(i).choices(WORDS, k=10)) for i in range(len(bits))]
    return [
        {"text": s, "speaker": "AB"[i % 2], "mean_bits": b, "flipped": False}
        for i, (s, b) in enumerate(zip(texts, bits, strict=True))
    ]


def test_draining_surprise_without_repeats_is_settled():
    bits = [6 * 0.9**i + 0.2 for i in range(40)]
    v = analyse(_turns(bits))
    assert v.regime == "settled"
    assert v.gain is not None and v.gain.g < 1 and v.gain.fixed_point < 2


def test_climbing_surprise_is_diverging():
    assert analyse(_turns([1 + 0.2 * i for i in range(40)])).regime == "diverging"


def test_short_runs_are_not_judged():
    assert analyse(_turns([1, 2, 3])).regime == "too-short"


def test_gain_fit_recovers_a_known_line():
    x = [10.0]
    for _ in range(20):
        x.append(0.6 * x[-1] + 1.0)
    g = fit_gain(x)
    assert g is not None
    assert g.g == pytest.approx(0.6) and g.fixed_point == pytest.approx(2.5)
    assert fit_gain([1, 1, 1, 1, 1]) is None


def test_flip_fires_from_the_agents_own_staleness():
    def stuck_until_flipped(view):
        if view and view[0].role == "system" and FLIP_NOTE in view[0].content:
            return "Something new: " + " ".join(random.choices(WORDS, k=8))
        return "Yes, I agree."

    a = Fake("a", stuck_until_flipped)
    b = Fake("b", stuck_until_flipped)
    t = run_dialogue(a, b, 30, Setup(flip_after=3))
    assert any(x.flipped for x in t)
    assert all(x.text.startswith("Something new") for x in t if x.flipped)
    assert analyse(t).flips == sum(x.flipped for x in t)
    t0 = run_dialogue(a, b, 30, Setup(flip_after=0))
    assert not any(x.flipped for x in t0)


def test_similarity():
    assert similarity("Hello there!", "hello   there!") == pytest.approx(1.0)
    assert similarity("abc", "") == 0.0
    assert similarity("the cat sat", "quartz engine") < 0.2


# --- the Hugging Face parts, with a fake tokenizer ---


class ChatTok:
    """ChatML-ish template; tokens are words, punctuation and tags, with offsets."""

    bos_token_id = None
    bos_token = None

    def __init__(self, refuse_system=False):
        self.refuse_system = refuse_system

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
        if self.refuse_system and any(m["role"] == "system" for m in msgs):
            raise ValueError("System role not supported")
        out = "".join(f"<|{m['role']}|>\n{m['content']}<|end|>\n" for m in msgs)
        return out + ("<|assistant|>\n" if add_generation_prompt else "")

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        pieces = [(m.start(), m.end()) for m in re.finditer(r"<\|\w+\|>|\w+|[^\w\s]", text)]
        return {"input_ids": list(range(1, len(pieces) + 1)), "offset_mapping": pieces}


def test_message_bits_scores_only_the_message_tokens():
    view = [Msg("system", "s"), Msg("user", "hi there"), Msg("assistant", "hello")]

    def score(ids):  # log p = -(position) * ln 2, so bits equal the token's position
        return -np.arange(1, len(ids), dtype=float) * math.log(2)

    bits = message_bits(ChatTok(), score, view, "big red dog.")
    assert len(bits) == 4  # big red dog .
    assert list(np.diff(bits)) == [1, 1, 1]  # consecutive positions near the end


def test_render_folds_the_system_prompt_when_refused():
    text = render(ChatTok(refuse_system=True), [Msg("system", "S"), Msg("user", "U")], True)
    assert text.startswith("<|user|>\nS\n\nU") and text.endswith("<|assistant|>\n")


def test_clean_reply():
    assert clean_reply("<think>\nhmm\n</think>\n\nHi there.") == "Hi there."
    assert clean_reply("One sentence. Two sentences. And a cut off th") == (
        "One sentence. Two sentences."
    )
    assert clean_reply("short cut") == "short cut"


# --- the runner and the CLI ---


def test_run_plan_writes_a_folder_and_the_cli_reads_it(tmp_path, capsys):
    agents = {"A": Fake("a", echo), "B": Fake("b", echo)}
    plan = Plan(turns=12, temperatures=(0.0,), flip_after=(0, 3), seeds=(0,))
    root = run_plan(plan, tmp_path, agents=agents)
    rows = list(csv.DictReader((root / "sweep.csv").open()))
    assert [r["run"] for r in rows] == ["t0-flip0-seed0", "t0-flip3-seed0"]
    conv = root / "t0-flip0-seed0"
    for f in ("turns.jsonl", "transcript.md", "verdict.json", "surprise.png"):
        assert (conv / f).exists()
    capsys.readouterr()
    assert main(["dialogue", "analyse", str(conv)]) == 0
    assert json.loads(capsys.readouterr().out)["regime"] == rows[0]["regime"]
