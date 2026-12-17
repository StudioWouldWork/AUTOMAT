"""Skills that nucleate and dissolve by description length (Solway et al. 2014; Lean section 10).

A run of options becomes a skill when naming it pays for itself: n uses x bits saved per use must
beat its upkeep plus a floor (pattern_nucleates_iff). Bits saved per use: the run spelled out
(L x log2 V) minus one skill token (log2 of the grown vocabulary). Upkeep: storing the run once,
plus making every other token in the window a little longer to code because the vocabulary grew.
That last term is why a pattern that occurs only by chance never pays (noise_never_nucleates). A
skill whose gain falls below the floor dissolves back into its options.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass


def count_runs(tokens: list[str], length: int) -> Counter[tuple[str, ...]]:
    """Non-overlapping counts of every run of this length, left to right."""
    counts: Counter[tuple[str, ...]] = Counter()
    last_end: dict[tuple[str, ...], int] = {}
    for i in range(len(tokens) - length + 1):
        run = tuple(tokens[i : i + length])
        if last_end.get(run, -1) <= i:
            counts[run] += 1
            last_end[run] = i + length
    return counts


def mdl_gain(
    n: int, length: int, vocab: int, n_skills: int, window: int, price: float = 1.0
) -> float:
    """Bits saved by naming a run that occurs n times in a window of `window` tokens, with the
    upkeep charged at `price` (1 is plain description length; sweeping it traces the Pareto
    front of memory cost against surprise, GENERALISED.md section 12)."""
    v_new = vocab + n_skills + 1
    saved = length * math.log2(vocab) - math.log2(v_new)
    upkeep = length * math.log2(vocab) + window * (math.log2(v_new) - math.log2(v_new - 1))
    return n * saved - price * upkeep


@dataclass
class Skill:
    run: tuple[str, ...]
    born: int
    gain: float

    @property
    def name(self) -> str:
        return "+".join(self.run)


class SkillBook:
    def __init__(
        self,
        vocab: int,
        window: int = 600,
        lengths: tuple[int, ...] = (2, 3, 4, 5),
        floor: float = 8.0,
        every: int = 50,
        price: float = 1.0,
    ):
        self.vocab, self.window, self.lengths = vocab, window, lengths
        self.floor, self.every, self.price = floor, every, price
        # Every run's uses over the whole life, counted in the `every` tokens new at each
        # revision: what a run is worth across tasks, where a window sees one task at a time.
        self.lifetime: Counter[tuple[str, ...]] = Counter()
        self.ever_named: set[tuple[str, ...]] = set()
        self.history: deque[str] = deque(maxlen=window)
        self.skills: dict[tuple[str, ...], Skill] = {}
        self.born: list[tuple[int, str]] = []
        self.dissolved: list[tuple[int, str]] = []
        self._steps = 0

    def observe(self, option: str, step: int) -> None:
        self.history.append(option)
        self._steps += 1
        if self._steps % self.every == 0 and len(self.history) >= self.window // 2:
            self.revise(step)

    def gains(self) -> dict[tuple[str, ...], float]:
        tokens = list(self.history)
        out = {}
        for length in self.lengths:
            for run, n in count_runs(tokens, length).items():
                if len(set(run)) == 1 and length > 2:
                    pass  # repeats of one option are allowed: "walk up" is a real habit
                out[run] = mdl_gain(
                    n, length, self.vocab, len(self.skills), len(tokens), self.price
                )
        return out

    def across_tasks(self) -> dict[str, int]:
        """Runs that no window could justify but the whole life does (nucleation counted in
        tasks: K > 1 + upkeep / shared). Upkeep is paid once, savings add up."""
        lifetime_only = 0
        for run, n in self.lifetime.items():
            if run in self.ever_named:
                continue
            whole = mdl_gain(n, len(run), self.vocab, len(self.skills), self.window, self.price)
            if whole > self.floor:
                lifetime_only += 1
        return {"named_in_a_window": len(self.ever_named), "pays_only_over_a_life": lifetime_only}

    def revise(self, step: int) -> None:
        tokens = list(self.history)
        new_from = len(tokens) - self.every  # runs ending here or later are new since last time
        for length in self.lengths:
            for i in range(max(0, new_from - length + 1), len(tokens) - length + 1):
                self.lifetime[tuple(tokens[i : i + length])] += 1
        g = self.gains()
        for run, skill in list(self.skills.items()):
            skill.gain = g.get(run, -math.inf)
            if skill.gain <= self.floor:
                del self.skills[run]
                self.dissolved.append((step, skill.name))
        for run, gain in sorted(g.items(), key=lambda kv: -kv[1]):
            if gain <= self.floor:
                break
            if run in self.skills or any(_inside(run, s) for s in self.skills):
                continue
            self.skills[run] = Skill(run, step, gain)
            self.ever_named.add(run)
            self.born.append((step, "+".join(run)))


def _inside(run: tuple[str, ...], other: tuple[str, ...]) -> bool:
    n = len(run)
    return n < len(other) and any(other[i : i + n] == run for i in range(len(other) - n + 1))
