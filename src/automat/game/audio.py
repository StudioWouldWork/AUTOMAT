"""What AUTOMAT hears: the game's sound per step, as a spectrum, a token and a surprise.

Each step's sound (every frame's samples, mono) becomes a log spectrum in `BANDS` bands plus its
loudness. Spectra are matched to prototypes, like places on the latent map: a close enough
spectrum is the same sound. The surprise is the count models' kind, Shannon surprise in bits,
of hearing this sound after the last one: the battle theme starting, a text box's beeps or a
door's chime should be rare transitions that grow common, so it should also habituate.
`flux` is the plain distance between this step's spectrum and the last, for comparison.
"""

from __future__ import annotations

import math

import numpy as np

BANDS = 16


def features(samples: np.ndarray, rate: int = 48000) -> np.ndarray:
    """samples: (n, 2) int8 stereo. Returns BANDS log band energies and the loudness (dB)."""
    x = samples.astype(np.float32).mean(axis=1) if len(samples) else np.zeros(1, np.float32)
    x = x - x.mean()
    loud = 10.0 * math.log10(float((x**2).mean()) + 1e-6)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / rate)
    edges = np.geomspace(60.0, min(12000.0, rate / 2), BANDS + 1)
    bands = np.array(
        [
            spec[(freqs >= lo) & (freqs < hi)].sum()
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    return np.concatenate([np.log10(bands + 1e-6), [loud]]).astype(np.float32)


class AudioSurprise:
    def __init__(self, threshold: float = 0.05, silence_db: float = -10.0, capacity: int = 4096):
        self.threshold = threshold  # cosine distance under which two spectra are one sound
        self.silence_db = silence_db  # quieter than this is silence, token 0
        self.protos = np.zeros((capacity, BANDS), np.float32)
        self.n = 1  # token 0 is silence
        self.counts: dict[tuple[int, int], int] = {}
        self.totals: dict[int, int] = {}
        self.follow: dict[int, set[int]] = {}
        self.token = 0
        self._last: np.ndarray | None = None
        self.surprise = 0.0
        self.flux = 0.0

    def _token(self, f: np.ndarray) -> int:
        if f[-1] < self.silence_db:
            return 0
        v = f[:BANDS] - f[:BANDS].mean()
        v = v / (np.linalg.norm(v) + 1e-9)
        if self.n > 1:
            p = self.protos[1 : self.n]
            j = int((p @ v).argmax())
            if 1.0 - float(p[j] @ v) <= self.threshold:
                return j + 1
        if self.n < len(self.protos):
            self.protos[self.n] = v
            self.n += 1
            return self.n - 1
        return 0

    def hear(self, f: np.ndarray) -> float:
        """Takes a step's features; sets token, surprise (bits) and flux; returns surprise."""
        prev = self.token
        tok = self._token(f)
        seen = self.follow.setdefault(prev, set())
        n, k = self.totals.get(prev, 0), len(seen)
        # Witten-Bell: room for a new sound in proportion to how many different ones followed.
        if tok in seen:
            p = self.counts[(prev, tok)] / (n + k)
        else:
            p = (k / (n + k) if n else 1.0) / max(self.n - k, 1)
        self.surprise = -math.log2(max(p, 1e-12))
        self.counts[(prev, tok)] = self.counts.get((prev, tok), 0) + 1
        self.totals[prev] = n + 1
        seen.add(tok)
        if self._last is not None:
            a, b = f[:BANDS] - f[:BANDS].mean(), self._last[:BANDS] - self._last[:BANDS].mean()
            self.flux = float(1.0 - (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        self._last = f
        self.token = tok
        return self.surprise
