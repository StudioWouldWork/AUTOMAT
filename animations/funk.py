"""The film as a song: an original funk groove whose players are the theorems.

Every instrument here is played as a drum: kick, snare and hats, and also the
bass, the clavinet and the horns, all short and percussive, all landing on a
16th-note grid. The groove leans on the one, the first beat of the bar.

Each scene is a verse (or the chorus). It scores itself from the same state
that draws its picture, so the music still demonstrates the theorem: who
plays, which notes, and how tight, all come from the scene's numbers. Every
scene is padded to a whole number of bars, so the grid runs unbroken across
cuts, and the song ends on the one.

Original music, written and synthesised here; no samples or recordings.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter
from sonify import SR, Mix

BPM = 100
BEAT = 60 / BPM
BAR = 4 * BEAT
STEP = BEAT / 4  # a 16th note
E1 = 41.20
E3 = E1 * 4
E4 = E1 * 8

# E dorian, the funk minor; semitones above E
DORIAN = (0, 2, 3, 5, 7, 9, 10)
EM9 = (0, 3, 7, 10, 14)  # E G B D F#

# the groove, one bar of 16ths: (step, gain)
KICK = ((0, 1.0), (6, 0.7), (10, 0.85))
SNARE = ((4, 0.9), (12, 0.9))
GHOST = ((7, 0.18), (9, 0.15), (15, 0.2))
HATS = tuple((s, 0.55 if s % 4 == 2 else 0.3) for s in range(0, 16, 2))
BASS = ((0, 0), (2, 12), (6, 3), (7, 5), (10, 7), (12, 10), (14, 12))  # (step, semitone)
# the hook: two bars of clavinet, (step in 32, semitone above E4)
HOOK = ((0, 7), (3, 10), (6, 12), (8, 10), (11, 7), (14, 5), (16, 7), (19, 3), (22, 0), (24, 3))


def _env(n, attack, decay):
    t = np.arange(n) / SR
    return np.minimum(t / max(attack, 1e-4), 1) * np.exp(-t / decay)


def kick(gain=1.0):
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    f = 45 + 85 * np.exp(-t * 28)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7)
    click = np.random.default_rng(1).normal(0, 1, n) * np.exp(-t * 400) * 0.3
    return (body + click) * gain


def snare(gain=1.0, seed=2):
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    noise = lfilter([1, -1], [1, -0.6], np.random.default_rng(seed).normal(0, 1, n))
    tone = np.sin(2 * np.pi * 185 * t)
    return (0.5 * noise * np.exp(-t * 22) + 0.5 * tone * np.exp(-t * 30)) * gain


def hat(gain=1.0, open_=False, seed=3):
    n = int((0.3 if open_ else 0.06) * SR)
    t = np.arange(n) / SR
    noise = np.random.default_rng(seed).normal(0, 1, n)
    hp = lfilter([1, -1], [1, 0.3], noise)
    return hp * np.exp(-t * (9 if open_ else 70)) * 0.35 * gain


def shaker(gain=1.0, seed=4):
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    noise = lfilter([1, -1], [1, 0.5], np.random.default_rng(seed).normal(0, 1, n))
    return noise * np.sin(np.pi * t / t[-1]) ** 2 * 0.25 * gain


def bass(freq, gain=1.0, dur=0.28):
    """Slap bass: a bright pluck with a thumb click, gone in a quarter second."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    saw = sum(np.sin(2 * np.pi * freq * h * t) / h * np.exp(-t * (6 + 6 * h)) for h in range(1, 8))
    click = np.random.default_rng(5).normal(0, 1, n) * np.exp(-t * 600) * 0.2
    return (saw * np.minimum(t / 0.003, 1) + click) * gain * 0.8


def clav(freq, gain=1.0, rough=0.0, dur=0.16):
    """Clavinet chop: a pulse wave with a very fast decay. `rough` detunes a
    twin, so a rough clav beats against itself."""
    n = int(dur * SR)
    t = np.arange(n) / SR

    def pulse(f):
        return sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3, 5, 7))

    sig = pulse(freq) + rough * pulse(freq * (1 + 0.045 * rough))
    return sig * _env(n, 0.002, 0.05) * gain * 0.35


def horn(freqs, gain=1.0, dur=0.22):
    """A horn stab: stacked saws, quick attack, short."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = sum(sum(np.sin(2 * np.pi * f * h * t + h) / h for h in range(1, 6)) for f in freqs) / len(
        freqs
    )
    env = np.minimum(t / 0.015, 1) * np.exp(-t * 9)
    return sig * env * gain * 0.4


def bell(freq, gain=1.0):
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    sig = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * freq * 2.76 * t)
    return sig * np.exp(-t * 4) * np.minimum(t / 0.002, 1) * gain * 0.3


def riser(dur, gain=1.0, seed=6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = lfilter([1, -1], [1, 0.2], np.random.default_rng(seed).normal(0, 1, n))
    return noise * (t / dur) ** 2 * 0.3 * gain


def semi(f0, s):
    return f0 * 2 ** (s / 12)


class Song:
    """A 16th-note grid over a Mix, starting at bar 0 at t = 0."""

    def __init__(self, mix: Mix, key: float = 0.0):
        self.mix = mix
        self.key = key  # semitones above E
        self.bars = int(round(mix.n / SR / BAR))

    def at(self, bar: int, step: float) -> float:
        return bar * BAR + step * STEP

    def q(self, t: float) -> float:
        """Snap a moment from the picture onto the next 16th."""
        return np.ceil(t / STEP - 1e-6) * STEP

    def hit(self, t: float, sample: np.ndarray, pan: float = 0.0) -> None:
        if 0 <= t < self.mix.n / SR:
            self.mix.add(sample, pan, int(t * SR))

    def drums(self, bar, kick_g=1.0, snare_g=1.0, hat_g=1.0, ghost_g=1.0, one=1.0):
        for s, g in KICK:
            self.hit(self.at(bar, s), kick(g * kick_g * (one if s == 0 else 1)))
        for s, g in SNARE:
            self.hit(self.at(bar, s), snare(g * snare_g))
        for s, g in GHOST:
            self.hit(self.at(bar, s), snare(g * ghost_g, seed=s))
        for s, g in HATS:
            self.hit(self.at(bar, s), hat(g * hat_g, seed=s), pan=0.3)

    def bassline(self, bar, gain=1.0, notes=BASS, key=None):
        k = self.key if key is None else key
        for s, n in notes:
            self.hit(self.at(bar, s), bass(semi(E1, n + k), gain))

    def hook(self, bar, gain=1.0, rough=0.0, jitter=0.0, pan=0.0, key=None, seed=0):
        """The two-bar hook, starting at `bar`. `jitter` (in 16ths) loosens it."""
        k = self.key if key is None else key
        rng = np.random.default_rng(seed)
        for s, n in HOOK:
            dt = rng.normal(0, jitter) * STEP if jitter else 0.0
            self.hit(self.at(bar, s) + dt, clav(semi(E4, n + k), gain, rough), pan)

    def stab(self, t, gain=1.0, key=None, pan=0.0):
        k = self.key if key is None else key
        self.hit(t, horn([semi(E3, c + k) for c in EM9], gain), pan)

    def the_one(self, bar, gain=1.0, key=None):
        """Everybody on the one: kick, bass, clav and horns, all at once."""
        k = self.key if key is None else key
        t = self.at(bar, 0)
        self.hit(t, kick(1.2 * gain))
        self.hit(t, bass(semi(E1, k), 1.2 * gain, dur=0.6))
        self.hit(t, clav(semi(E4, 7 + k), gain))
        self.stab(t, 1.2 * gain, key=k)
        self.hit(t, hat(0.8 * gain, open_=True))
