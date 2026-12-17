"""Audio helpers shared by the baselines and the viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy import signal


def load_mono(path: Path, sr: int | None = 16_000) -> tuple[NDArray[np.float64], int]:
    """Read audio as mono float64, resampled to `sr` (None keeps the file's rate)."""
    data, rate = sf.read(str(path), dtype="float64", always_2d=True)
    x = data.mean(axis=1)
    if sr is not None and rate != sr:
        g = np.gcd(int(rate), int(sr))
        x = signal.resample_poly(x, sr // g, rate // g)
        rate = sr
    return x, int(rate)


def log_spectrogram(
    x: NDArray[np.float64], sr: int, hop: float = 0.02, win: float = 0.05
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Frequencies (Hz), frame times (s) and power in dB, shape (freqs, frames)."""
    nperseg = int(win * sr)
    noverlap = nperseg - int(hop * sr)
    f, t, z = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap)
    power = np.abs(z) ** 2
    return f, t, 10.0 * np.log10(power + 1e-10)
