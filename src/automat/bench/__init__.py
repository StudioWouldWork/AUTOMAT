"""Step 1: the surprise bench. Clips in, traces and scores out, one run folder per run."""

from automat.bench.config import BenchConfig, ClipSpec, ModelSpec
from automat.bench.peaks import peak_hit_rate, pick_peaks
from automat.bench.run import RunFolder, run_bench

__all__ = [
    "BenchConfig",
    "ClipSpec",
    "ModelSpec",
    "RunFolder",
    "peak_hit_rate",
    "pick_peaks",
    "run_bench",
]
