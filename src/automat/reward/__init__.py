"""Reward: resolution of surprise, the noise floor, and reading the room.

Each function here is constrained by a theorem in automat-lean/AutomatTheorems.lean; the tests in
tests/guardrails carry the same names.
"""

from automat.reward.resolution import (
    fun,
    noise_scale,
    raw_resolution_strokes,
    resolution,
)
from automat.reward.squares import Square, means, read_the_room

__all__ = [
    "Square",
    "fun",
    "means",
    "noise_scale",
    "raw_resolution_strokes",
    "read_the_room",
    "resolution",
]
