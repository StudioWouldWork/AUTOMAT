"""Stand-in players for recording traces before AUTOMAT plays.

The biased random walker makes the diverse play the multimodal JEPA paper found better than expert
play for pretraining: it favours moving, repeats a direction for a while, and presses A often so
dialogue advances. It never presses Start, so it does not wander into menus and save.
"""

from __future__ import annotations

import numpy as np

from automat.game.state import GameState

MOVES = ("up", "down", "left", "right")


class BiasedRandom:
    def __init__(self, seed: int = 0, keep: float = 0.8, p_a: float = 0.25, p_b: float = 0.05):
        self.rng = np.random.default_rng(seed)
        self.keep, self.p_a, self.p_b = keep, p_a, p_b
        self.direction = "up"

    def probabilities(self, state: GameState) -> dict[str, float]:
        p_a = 0.6 if (state.text or state.in_battle) else self.p_a
        move = 1.0 - p_a - self.p_b
        probs = {"a": p_a, "b": self.p_b}
        for d in MOVES:
            share = self.keep if d == self.direction else (1 - self.keep) / 3
            probs[d] = move * share
        return probs

    def __call__(self, state: GameState) -> tuple[str, float]:
        probs = self.probabilities(state)
        names = list(probs)
        p = np.array([probs[n] for n in names])
        action = names[int(self.rng.choice(len(names), p=p / p.sum()))]
        if action in MOVES:
            self.direction = action
        return action, probs[action]
