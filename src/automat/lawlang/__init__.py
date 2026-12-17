"""lawlang: a small language for talking about the laws of learning.

Every word of the language is a term named after what a Lean theorem is
about, and a term is only well formed when the theorem's hypotheses hold.
Two parties can talk to each other in nothing but these terms (a deliberate
crutch), and the conversation is a duplex loop: each side says only the terms
it still finds surprising, the other side learns from them, and the loop goes
quiet when nothing is surprising any more. That silence is the grounded
equilibrium of `grounded_equilibrium_needs_no_words`.

The language is plain data, so it does not depend on Manim: Manim is one
renderer for it (see `animations/duplex.py`), and a live renderer or a model
could speak the same terms.

Syntax, one term per line:

    keep(n=6, saved=1, upkeep=3, floor=1)
    phase(phi=0.4)

A message is a list of terms; the empty message is silence.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

__all__ = [
    "TERMS",
    "LanguageError",
    "Param",
    "Term",
    "TermSpec",
    "Turn",
    "Party",
    "duplex",
    "format_message",
    "format_term",
    "parse",
    "parse_message",
]


class LanguageError(ValueError):
    """A message that is not in the language: unknown word, wrong argument,
    or an argument that breaks the theorem's hypotheses."""


@dataclass(frozen=True)
class Param:
    name: str
    lo: float
    hi: float
    meaning: str

    @property
    def scale(self) -> float:
        return self.hi - self.lo


@dataclass(frozen=True)
class TermSpec:
    name: str
    theorems: tuple[str, ...]
    params: tuple[Param, ...]
    meaning: str
    # The theorem's hypotheses: returns an error message, or None when they hold.
    check: Callable[[dict[str, float]], str | None]
    # What the theorem says follows, in words.
    reading: Callable[[dict[str, float]], str]

    def param(self, name: str) -> Param:
        for p in self.params:
            if p.name == name:
                return p
        raise LanguageError(f"{self.name} has no argument {name!r}")


def _nonneg(*names: str) -> Callable[[dict[str, float]], str | None]:
    def check(a: dict[str, float]) -> str | None:
        for n in names:
            if a[n] < 0:
                return f"{n} must be at least 0"
        return None

    return check


def _surprise_check(a: dict[str, float]) -> str | None:
    if a["start"] < a["floor"]:
        return "surprise cannot start below its floor (hypothesis atFloor)"
    return None


def _keep_check(a: dict[str, float]) -> str | None:
    if a["saved"] <= 0:
        return "saved must be positive (hypothesis hs)"
    return _nonneg("n", "upkeep", "floor")(a)


def _keep_reading(a: dict[str, float]) -> str:
    critical = (a["upkeep"] + a["floor"]) / a["saved"]
    kept = a["n"] > critical
    return f"{'kept' if kept else 'dropped'}: critical frequency {critical:.2f}"


def _phase_reading(a: dict[str, float]) -> str:
    holds = a["a"] + 4 * a["b"] > 0
    return "in phase holds" if holds else "in phase does not hold"


def _target_reading(a: dict[str, float]) -> str:
    k = round(a["steps"])
    pays = a["gap"] * (1 - a["c"] ** k)
    return f"{'flip' if pays > k * a['eps'] else 'stay'}: pays {pays:.2f} vs {k * a['eps']:.2f}"


def _workspace_check(a: dict[str, float]) -> str | None:
    if a["mine"] > a["capacity"]:
        return "cannot hold more slots than the table has"
    return None


TERMS: dict[str, TermSpec] = {
    t.name: t
    for t in (
        TermSpec(
            name="surprise",
            theorems=("fun_bounded_by_resolvable_surprise", "noisy_tv_pays_no_fun"),
            params=(
                Param("start", 0, 5, "surprise at the start"),
                Param("floor", 0, 5, "the noise floor"),
            ),
            meaning="a surprise curve falling to its floor",
            check=_surprise_check,
            reading=lambda a: f"total fun at most {a['start'] - a['floor']:.2f}",
        ),
        TermSpec(
            name="ledger",
            theorems=("uncertainty_ledger", "learning_is_fed_by_the_world"),
            params=(
                Param("uncertainty", 0, 10, "uncertainty now"),
                Param("learned", 0, 5, "learned this step"),
                Param("created", 0, 5, "created by the world this step"),
                Param("forgotten", 0, 5, "forgotten this step"),
            ),
            meaning="one step of the first law",
            check=_nonneg("uncertainty", "learned", "created", "forgotten"),
            reading=lambda a: (
                "uncertainty next = "
                f"{a['uncertainty'] - a['learned'] + a['created'] + a['forgotten']:.2f}"
            ),
        ),
        TermSpec(
            name="keep",
            theorems=("pattern_nucleates_iff", "pattern_crystallizes", "pattern_dissolves"),
            params=(
                Param("n", 0, 10, "times the pattern was seen"),
                Param("saved", 0, 3, "bits saved per use"),
                Param("upkeep", 0, 10, "bits to keep the rule"),
                Param("floor", 0, 5, "the noise floor"),
            ),
            meaning="keep or drop a rule: a Landau well",
            check=_keep_check,
            reading=_keep_reading,
        ),
        TermSpec(
            name="flip",
            theorems=("stale_basin_triggers_flip", "learning_holds_off_flip"),
            params=(
                Param("pressure", 0, 12, "moments of near-zero fun in a row"),
                Param("theta", 1, 12, "the threshold"),
            ),
            meaning="boredom pressure against the flip threshold",
            check=_nonneg("pressure", "theta"),
            reading=lambda a: "flips" if a["pressure"] >= a["theta"] else "holds",
        ),
        TermSpec(
            name="phase",
            theorems=("in_phase_holds_iff", "anti_phase_holds_iff"),
            params=(
                Param("phi", -math.pi, math.pi, "relative phase of the two rhythms"),
                Param("a", 0, 2, "HKB a"),
                Param("b", 0, 2, "HKB b"),
            ),
            meaning="two rhythms and the phase between them",
            check=lambda a: None,
            reading=_phase_reading,
        ),
        TermSpec(
            name="target",
            theorems=("flip_to_a_gap_pays", "forgetting_is_fake_fun"),
            params=(
                Param("gap", 0, 5, "surprise above the target region's floor"),
                Param("c", 0, 0.99, "fraction of the gap left after each step"),
                Param("steps", 1, 50, "planning horizon K"),
                Param("eps", 0, 1, "fun per step in the stale basin"),
            ),
            meaning="where a flip should go: a region with a gap",
            check=_nonneg("gap", "c", "eps"),
            reading=_target_reading,
        ),
        TermSpec(
            name="stall",
            theorems=("weighted_laws_can_stall",),
            params=(
                Param("far", -5, 5, "net pull of the weighted laws far from the goal"),
                Param("near", -5, 5, "net pull close to the goal"),
            ),
            meaning="two weighted laws pulling against each other (Runaround)",
            check=lambda a: None,
            reading=lambda a: (
                "a balance point exists: the robot can circle there"
                if a["far"] >= 0 >= a["near"]
                else "no guaranteed balance point"
            ),
        ),
        TermSpec(
            name="workspace",
            theorems=(
                "taking_the_blocks",
                "taking_from_a_faster_learner_never_pays",
                "broadcasting_never_hurts",
            ),
            params=(
                Param("capacity", 1, 20, "slots on the shared table"),
                Param("mine", 0, 20, "slots I hold"),
                Param("r_me", 0, 2, "what I learn per slot"),
                Param("r_them", 0, 2, "what my partner learns per slot"),
            ),
            meaning="a workspace two partners share: the blocks on the table",
            check=_workspace_check,
            reading=lambda a: (
                "taking a block helps the pair"
                if a["r_me"] > a["r_them"]
                else "taking a block does not help the pair"
            ),
        ),
    )
}


@dataclass(frozen=True)
class Term:
    name: str
    args: tuple[tuple[str, float], ...]

    @property
    def spec(self) -> TermSpec:
        return TERMS[self.name]

    def as_dict(self) -> dict[str, float]:
        return dict(self.args)

    def reading(self) -> str:
        return self.spec.reading(self.as_dict())

    @staticmethod
    def make(name: str, **args: float) -> Term:
        return _validate(name, args)


_TERM_RE = re.compile(r"^\s*([a-z_]+)\s*\((.*)\)\s*$")
_ARG_RE = re.compile(r"^\s*([a-z_]+)\s*=\s*([-+]?\d+(?:\.\d+)?)\s*$")


def _validate(name: str, args: dict[str, float]) -> Term:
    if name not in TERMS:
        raise LanguageError(f"{name!r} is not a word of the language")
    spec = TERMS[name]
    for k, v in args.items():
        p = spec.param(k)
        if not (p.lo <= v <= p.hi):
            raise LanguageError(f"{name}.{k}={v} is outside [{p.lo}, {p.hi}]")
    missing = [p.name for p in spec.params if p.name not in args]
    if missing:
        raise LanguageError(f"{name} is missing {', '.join(missing)}")
    full = {p.name: float(args[p.name]) for p in spec.params}
    err = spec.check(full)
    if err:
        raise LanguageError(f"{name}: {err}")
    return Term(name, tuple(full.items()))


def parse(line: str, defaults: dict[str, dict[str, float]] | None = None) -> Term:
    """Parse one term. `defaults` fills arguments the line leaves out (the
    listener's current view), so a speaker can say only what changed."""
    m = _TERM_RE.match(line)
    if not m:
        raise LanguageError(f"not a term: {line!r}")
    name, body = m.group(1), m.group(2)
    args: dict[str, float] = dict((defaults or {}).get(name, {}))
    if body.strip():
        for part in body.split(","):
            am = _ARG_RE.match(part)
            if not am:
                raise LanguageError(f"not an argument: {part!r}")
            args[am.group(1)] = float(am.group(2))
    return _validate(name, args)


def parse_message(text: str, defaults: dict[str, dict[str, float]] | None = None) -> list[Term]:
    return [parse(line, defaults) for line in text.splitlines() if line.strip()]


def format_term(term: Term, only: Iterable[str] | None = None) -> str:
    keep = set(only) if only is not None else None
    body = ", ".join(f"{k}={v:.2f}" for k, v in term.args if keep is None or k in keep)
    return f"{term.name}({body})"


def format_message(terms: list[Term]) -> str:
    return "\n".join(format_term(t) for t in terms)


# --------------------------------------------------------------------------
# The duplex loop
# --------------------------------------------------------------------------


@dataclass
class Party:
    """One side of the conversation. `view` is what it means by each term;
    `heard` is the last thing the other side said for each term; `rate` is how
    far it moves its own view toward what it hears (0: it never learns)."""

    name: str
    view: dict[str, dict[str, float]]
    rate: float
    heard: dict[str, dict[str, float]] = field(default_factory=dict)
    # what this side said last turn; silence about it in the reply means "agreed"
    last_said: dict[tuple[str, str], float] = field(default_factory=dict)

    def surprise(self, name: str, key: str) -> float:
        """How far the other side's last word on `name.key` is from this side's
        view, as a fraction of the argument's range. Never heard: maximal."""
        if name not in self.heard:
            return math.inf
        scale = TERMS[name].param(key).scale
        return abs(self.view[name][key] - self.heard[name][key]) / scale

    def speak(self, tol: float) -> list[tuple[Term, tuple[str, ...]]]:
        """Say only the arguments still surprising: each returned term is full
        (for the listener to check), with the subset of arguments spoken."""
        out = []
        for name, args in self.view.items():
            said = tuple(k for k in args if self.surprise(name, k) > tol)
            if said:
                out.append((_validate(name, args), said))
        self.last_said = {(t.name, k): t.as_dict()[k] for t, said in out for k in said}
        return out

    def listen(self, message: list[tuple[Term, tuple[str, ...]]]) -> None:
        replied = {(t.name, k) for t, said in message for k in said}
        for (name, k), v in self.last_said.items():
            if (name, k) not in replied:  # silence is assent: the other now holds v
                self.heard.setdefault(name, dict(self.view[name]))[k] = v
        self.last_said = {}
        for term, said in message:
            heard = self.heard.setdefault(term.name, dict(self.view[term.name]))
            for k in said:
                v = term.as_dict()[k]
                heard[k] = v
                self.view[term.name][k] += self.rate * (v - self.view[term.name][k])
            # moving toward a well-formed view keeps it well formed only when the
            # hypotheses are convex (they are, for every term here); check anyway
            _validate(term.name, self.view[term.name])


@dataclass(frozen=True)
class Turn:
    speaker: str
    lines: tuple[str, ...]  # what was said, in the language
    words: int  # arguments spoken: the cost of the message
    views: dict[str, dict[str, dict[str, float]]]  # each party's view after the turn


def duplex(a: Party, b: Party, tol: float = 0.02, max_turns: int = 60) -> list[Turn]:
    """Let the parties talk, alternately, until two turns in a row are silent
    (the grounded equilibrium) or `max_turns` runs out (a stuck one)."""
    turns: list[Turn] = []
    speaker, listener = a, b
    quiet = 0
    for _ in range(max_turns):
        message = speaker.speak(tol)
        listener.listen(message)
        lines = tuple(format_term(t, said) for t, said in message)
        words = sum(len(said) for _, said in message)
        views = {p.name: {k: dict(v) for k, v in p.view.items()} for p in (a, b)}
        turns.append(Turn(speaker.name, lines, words, views))
        quiet = quiet + 1 if words == 0 else 0
        if quiet >= 2:
            break
        speaker, listener = listener, speaker
    return turns
