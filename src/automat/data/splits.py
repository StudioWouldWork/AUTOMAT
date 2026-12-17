"""Train, dev and test splits, by whole show.

A show goes to one split only, chosen by a hash of its name and a seed, so the assignment is stable
when new shows are added and does not depend on the order sessions are read in. Tuning reads train
and dev; the test split is scored once, against a gate committed beforehand.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from automat.data.corpus import Session

SplitName = Literal["train", "dev", "test"]


@dataclass(frozen=True)
class Split:
    train: list[Session] = field(default_factory=list)
    dev: list[Session] = field(default_factory=list)
    test: list[Session] = field(default_factory=list)

    def shows(self, name: SplitName) -> set[str]:
        return {s.show for s in getattr(self, name)}


def assign(show: str, seed: int, dev: float, test: float) -> SplitName:
    digest = hashlib.sha256(f"{seed}:{show}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    if u < test:
        return "test"
    if u < test + dev:
        return "dev"
    return "train"


def split_by_show(
    sessions: Iterable[Session], *, seed: int = 0, dev: float = 0.2, test: float = 0.2
) -> Split:
    if not (dev >= 0 and test >= 0 and dev + test < 1):
        raise ValueError("dev and test must be fractions that leave room for train")
    out: dict[SplitName, list[Session]] = {"train": [], "dev": [], "test": []}
    for s in sessions:
        out[assign(s.show, seed, dev, test)].append(s)
    return Split(**out)
