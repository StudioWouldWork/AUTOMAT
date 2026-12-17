"""The baselines step 1 must beat: loudness, a Foote novelty curve, and pauses between words."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d

from automat.surprise.audio import load_mono, log_spectrogram
from automat.surprise.base import Clip, Modality, Trace


def _need_audio(clip: Clip):
    if clip.audio is None:
        raise ValueError(f"clip {clip.id} has no audio")
    return clip.audio


@dataclass
class Loudness:
    """RMS level in dB per hop."""

    hop: float = 0.05
    sr: int = 16_000
    name: str = "loudness"
    version: str = "1"
    modality: Modality = "signal"

    def trace(self, clip: Clip) -> Trace:
        x, sr = load_mono(_need_audio(clip), self.sr)
        n = int(self.hop * sr)
        frames = len(x) // n
        rms = np.sqrt(np.mean(x[: frames * n].reshape(frames, n) ** 2, axis=1) + 1e-12)
        t = (np.arange(frames) + 0.5) * self.hop
        return Trace(clip.id, self.name, self.version, self.modality, "dB", t, 20 * np.log10(rms))


def checkerboard(size: int) -> NDArray[np.float64]:
    """Gaussian-tapered checkerboard kernel of side 2*size (Foote 2000)."""
    r = np.arange(-size, size) + 0.5
    sign = np.sign(r)[:, None] * np.sign(r)[None, :]
    taper = np.exp(-((r[:, None] ** 2 + r[None, :] ** 2) / (2 * (size / 2) ** 2)))
    return sign * taper


@dataclass
class FooteNovelty:
    """Novelty from a checkerboard kernel slid along the self-similarity of spectral frames."""

    hop: float = 0.1
    kernel_seconds: float = 3.0
    sr: int = 16_000
    name: str = "foote"
    version: str = "1"
    modality: Modality = "signal"

    def trace(self, clip: Clip) -> Trace:
        x, sr = load_mono(_need_audio(clip), self.sr)
        _, t, db = log_spectrogram(x, sr, hop=self.hop, win=2 * self.hop)
        feats = db.T - db.T.mean(axis=1, keepdims=True)
        feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9
        size = max(1, int(self.kernel_seconds / self.hop / 2))
        kernel = checkerboard(size)
        # Only the band around the diagonal is needed, so long clips never build the full matrix.
        padded = np.pad(feats, ((size, size), (0, 0)), mode="edge")
        nov = np.empty(len(t))
        for i in range(len(t)):
            block = padded[i : i + 2 * size]
            nov[i] = float(((block @ block.T) * kernel).sum())
        nov = uniform_filter1d(np.maximum(nov, 0.0), 3)
        peak = nov.max()
        if peak > 0:
            nov = nov / peak
        return Trace(clip.id, self.name, self.version, self.modality, "novelty", t, nov)


@dataclass
class Pause:
    """The silence before each word, in seconds, from the transcript's word times.

    The obvious boundary cue: a speaker pauses between events. A surprise curve that finds
    boundaries only where this one does adds nothing.
    """

    name: str = "pause"
    version: str = "1"
    modality: Modality = "text"

    def trace(self, clip: Clip) -> Trace:
        if clip.session is None:
            raise ValueError(f"clip {clip.id} has no transcript; the pause baseline needs one")
        words = [w for line in clip.session.lines for w in line.words]
        if len(words) < 2:
            raise ValueError(f"clip {clip.id} has no word times")
        t = np.array([w.t_start for w in words[1:]])
        gap = np.array(
            [max(0.0, b.t_start - a.t_end) for a, b in zip(words[:-1], words[1:], strict=True)]
        )
        labels = [w.text for w in words[1:]]
        return Trace(clip.id, self.name, self.version, self.modality, "seconds", t, gap, labels)
