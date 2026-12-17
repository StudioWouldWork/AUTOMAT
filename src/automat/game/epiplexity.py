"""Epiplexity and time-bounded entropy of a surprise stream (Finzi et al., From Entropy to
Epiplexity, arXiv 2601.03220), by the prequential estimate.

A learner's surprise (bits a step) falls as it learns and settles near a floor. The floor is the
time-bounded entropy: what this learner, with its compute, cannot predict (noise to it). The area
of the surprise curve above that floor is the epiplexity: the structure it took in on the way.

floor = mean surprise over the last `window` steps
epiplexity = sum over steps of (surprise - floor), in bits
entropy = floor, in bits a step

A learner that forgets and relearns pays the structure again, so sleep, flips and pruning show up
here as extra epiplexity. A dark room shows a low floor and little epiplexity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Epiplexity:
    window: int = 2000
    n: int = 0
    total: float = 0.0
    recent: deque[float] = field(default_factory=deque)

    def add(self, bits: float) -> None:
        self.n += 1
        self.total += bits
        self.recent.append(bits)
        if len(self.recent) > self.window:
            self.recent.popleft()

    def result(self) -> dict[str, Any]:
        if not self.n:
            return {"steps": 0}
        floor = sum(self.recent) / len(self.recent)
        return {
            "steps": self.n,
            "epiplexity_bits": round(self.total - self.n * floor, 1),
            "entropy_bits_per_step": round(floor, 4),
            "total_bits": round(self.total, 1),
        }


class EpiplexityBook:
    """One estimate per stream, and per stream per key (a map, or a place)."""

    def __init__(self, window: int = 2000, key_window: int = 50) -> None:
        self.window, self.key_window = window, key_window
        self.streams: dict[str, Epiplexity] = {}
        self.keyed: dict[str, dict[Any, Epiplexity]] = {}

    def add(self, stream: str, bits: float, key: Any = None) -> None:
        self.streams.setdefault(stream, Epiplexity(self.window)).add(bits)
        if key is not None:
            d = self.keyed.setdefault(stream, {})
            d.setdefault(key, Epiplexity(self.key_window)).add(bits)

    def result(self, top: int = 10) -> dict[str, Any]:
        out: dict[str, Any] = {k: v.result() for k, v in self.streams.items()}
        for stream, d in self.keyed.items():
            res = {k: v.result() for k, v in d.items()}
            total = sum(r.get("epiplexity_bits", 0.0) for r in res.values())
            best = sorted(res.items(), key=lambda kv: -kv[1].get("epiplexity_bits", 0.0))[:top]
            out[stream]["by_key_sum_bits"] = round(total, 1)
            out[stream]["by_key_top"] = {str(k): r for k, r in best}
        return out
