"""The soundtrack is the maths, heard.

Each scene samples the same state that draws the picture (its trackers, its
lawlang views) once per frame, and a score turns that state into sound with
one fixed vocabulary, so a sound means the same thing in every scene:

  surprise     pitch above its chord tone, plus a detuned twin that beats.
               High surprise is high and rough; at the floor it is consonant.
  noise floor  hiss. The noisy TV is loud hiss; the quiet place is quiet.
  learning     a pluck for each drop in surprise, louder for bigger drops.
  structure    the bass. A kept rule is a bass note that locks in.
  pressure     a tension tone that rises and trembles as boredom adds up.
  flip         a swell, and the key moves up a fourth: a new game.
  words        a short blip per word. The grounded equilibrium is silent.
  two parties  left and right channels. Disagreement is an interval between
               them; agreement is unison.

Timescales are frequency bands, after the slaving hierarchy: slow structure
in the bass (around D2), learning in the middle (around D4), moments and
words on top (around D6). The slow band sets the key, and the middle voice is
pulled onto the key's chord tones as its surprise settles: the fast variables
are enslaved to the slow one.

Only numpy is needed. A scene mixes in `Sonic`, calls `sonic_setup()` first,
registers what to sample with `track`, marks moments with `event`, and calls
`sonic_finish(score)` last.
"""

from __future__ import annotations

import os
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

SR = 44100
D2, D4, D6 = 73.42, 293.66, 1174.66
MAJOR = (0, 4, 7, 12)  # chord tones in semitones above the root


def semis(f0: float, s):
    return f0 * 2.0 ** (np.asarray(s) / 12.0)


class Mix:
    """A stereo buffer with helpers. Pan runs from -1 (left) to 1 (right)."""

    def __init__(self, seconds: float):
        self.n = max(int(round(seconds * SR)), 1)
        self.buf = np.zeros((self.n, 2))
        self.t = np.arange(self.n) / SR

    def add(self, mono: np.ndarray, pan: float | np.ndarray = 0.0, start: int = 0) -> None:
        mono = mono[: self.n - start]
        p = np.asarray(pan) if np.ndim(pan) else np.full(len(mono), pan)
        p = p[: len(mono)]
        left = np.cos((p + 1) * np.pi / 4)
        right = np.sin((p + 1) * np.pi / 4)
        self.buf[start : start + len(mono), 0] += mono * left
        self.buf[start : start + len(mono), 1] += mono * right

    # continuous voices -----------------------------------------------------

    def tone(self, freq, amp, pan=0.0, harmonics=(1.0, 0.35, 0.12), rough=None) -> None:
        """A voice whose pitch and loudness follow control curves. `rough` in
        [0, 1] adds a detuned twin, so the voice beats: that is dissonance."""
        freq = np.broadcast_to(np.asarray(freq, float), (self.n,))
        amp = np.broadcast_to(np.asarray(amp, float), (self.n,))
        phase = 2 * np.pi * np.cumsum(freq) / SR
        out = sum(h * np.sin((k + 1) * phase) for k, h in enumerate(harmonics))
        if rough is not None:
            rough = np.broadcast_to(np.asarray(rough, float), (self.n,))
            phase2 = 2 * np.pi * np.cumsum(freq * (1 + 0.045 * rough)) / SR
            twin = sum(h * np.sin((k + 1) * phase2) for k, h in enumerate(harmonics))
            out = out + rough * twin
        self.add(out * amp / sum(harmonics), pan)

    def hiss(self, amp, pan=0.0, seed=0) -> None:
        from scipy.signal import lfilter

        rng = np.random.default_rng(seed)
        w = rng.normal(0, 1, self.n)
        # a gentle low-pass so it sounds like static, not a whistle
        out = lfilter([0.18], [1, -0.82], w)
        self.add(out * np.broadcast_to(np.asarray(amp, float), (self.n,)) * 0.6, pan)

    # events ----------------------------------------------------------------

    def pluck(self, at: float, freq: float, amp: float, pan: float = 0.0, dur: float = 1.2) -> None:
        k = int(dur * SR)
        t = np.arange(k) / SR
        env = np.exp(-t * 5.0) * np.minimum(t / 0.004, 1)
        sig = sum(np.sin(2 * np.pi * freq * (h + 1) * t) * 0.5**h for h in range(4))
        self.add(sig * env * amp * 0.5, pan, int(at * SR))

    def blip(self, at: float, freq: float, amp: float, pan: float = 0.0) -> None:
        k = int(0.06 * SR)
        t = np.arange(k) / SR
        env = np.sin(np.pi * t / t[-1]) ** 2
        self.add(np.sin(2 * np.pi * freq * t) * env * amp, pan, int(at * SR))

    def swell(
        self, at: float, root: float, amp: float = 0.5, dur: float = 2.2, pan: float = 0.0
    ) -> None:
        """The flip: noise rises, then a fresh chord a fourth up."""
        k = int(dur * SR)
        t = np.arange(k) / SR
        rng = np.random.default_rng(int(at * 1000))
        noise = rng.normal(0, 1, k) * np.clip(t / (dur * 0.4), 0, 1) * (t < dur * 0.45)
        self.add(noise * amp * 0.25, pan, int(at * SR))
        new_root = root * 2 ** (5 / 12)
        chord = sum(np.sin(2 * np.pi * semis(new_root, s) * t) for s in MAJOR) / len(MAJOR)
        env = np.clip((t - dur * 0.4) / 0.05, 0, 1) * np.exp(-np.maximum(t - dur * 0.4, 0) * 1.5)
        self.add(chord * env * amp, pan, int(at * SR))

    def finish(self, path: Path, gain: float | None = None) -> Path:
        if gain is None:  # each scene on its own: normalise to its peak
            peak = np.max(np.abs(self.buf)) or 1.0
            data = np.clip(self.buf / peak * 0.85, -1, 1)
        else:  # a song: one fixed gain for every scene, and a soft limiter
            data = np.tanh(self.buf * gain)
        # fade the edges so scenes cut cleanly
        f = min(int(0.05 * SR), self.n // 2)
        ramp = np.linspace(0, 1, f)[:, None]
        data[:f] *= ramp
        data[-f:] *= ramp[::-1]
        pcm = (data * 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        return path


def toward_chord(freq: np.ndarray, root: float, pull: np.ndarray) -> np.ndarray:
    """Slaving: pull a pitch onto the nearest chord tone of the slow band's key,
    by `pull` in [0, 1]. Free when surprise is high, enslaved when it settles."""
    s = 12 * np.log2(np.maximum(freq, 1e-6) / root)
    tones = np.array([o * 12 + c for o in range(-2, 4) for c in MAJOR[:3]], float)
    nearest = tones[np.argmin(np.abs(s[:, None] - tones[None, :]), axis=1)]
    return root * 2 ** ((s + pull * (nearest - s)) / 12)


def surprise_voice(mix: Mix, level, root: float = D4, amp=0.35, pan=0.0) -> None:
    """Surprise in [0, 1]: pitch up to an octave above the root, rough when
    high, pulled onto the chord as it settles."""
    level = np.clip(np.asarray(level, float), 0, 1)
    raw = root * 2 ** (level * 1.0)
    f = toward_chord(raw, root, 1 - level)
    mix.tone(f, amp, pan=pan, rough=level)


def plucks_from_rises(
    mix: Mix,
    level: np.ndarray,
    root: float = D6 / 2,
    pan: float = 0.0,
    step: float = 0.2,
    gain: float = 0.45,
    sign: float = 1.0,
) -> None:
    """Learning, heard: a pluck for each rise of `sign * level` within a window
    of `step` seconds, louder for a bigger rise, climbing the chord as it goes."""
    k = int(step * SR)
    count = 0
    for i in range(0, mix.n - k, k):
        rise = sign * (level[i + k] - level[i])
        if rise > 0.004:
            tone = MAJOR[count % 3] + 12 * ((count // 3) % 2)
            mix.pluck(i / SR, float(semis(root, tone)), min(1.0, rise * 6) * gain, pan)
            count += 1


def ticks_from_phase(mix: Mix, phase: np.ndarray, freq: float, amp, pan: float = 0.0) -> None:
    """A rhythm: one tick each time a rotating phase completes a turn."""
    turns = np.floor(phase / (2 * np.pi))
    idx = np.nonzero(np.diff(turns) != 0)[0]
    amp = np.broadcast_to(np.asarray(amp, float), (mix.n,))
    for i in idx:
        if amp[i] > 0.01:
            mix.pluck(i / SR, freq, float(amp[i]), pan, dur=0.5)


# AUTOMAT_SONG=1 scores every scene as a verse of one funk song (see funk.py)
SONG = os.environ.get("AUTOMAT_SONG") == "1"
SONG_GAIN = 0.55


class Sonic:
    """Mixin for a Manim Scene: sample state each frame, then score it."""

    def sonic_setup(self) -> None:
        self._tracks: dict[str, Callable[[], float]] = {}
        self._rows: list[tuple[float, dict[str, float]]] = []
        self._events: list[tuple[float, str, dict]] = []

        def sample(dt):
            self._rows.append(
                (self.renderer.time, {k: float(f()) for k, f in self._tracks.items()})
            )

        self.add_updater(sample)

    def track(self, name: str, fn: Callable[[], float]) -> None:
        self._tracks[name] = fn

    def event(self, kind: str, after: float = 0.0, **kw) -> None:
        self._events.append((self.renderer.time + after, kind, kw))

    def now(self) -> float:
        return self.renderer.time

    def sonic_finish(self, score: Callable[[Mix, Callable[[str], np.ndarray], list], None]) -> None:
        song = SONG and hasattr(self, "funk")
        if song:
            from funk import BAR

            # pad to a whole number of bars, so the grid runs on across the cut
            # count in frames, so video and audio end on the same sample
            fps = self.renderer.camera.frame_rate
            have = int(round(self.renderer.time * fps))
            bars = int(np.ceil(have / (BAR * fps) - 1e-6))
            need = int(round(bars * BAR * fps)) - have
            if need > 0:
                self.wait(need / fps - 1e-6)
            self.renderer.time = bars * BAR
        total = self.renderer.time
        mix = Mix(total)
        times = np.array([r[0] for r in self._rows]) if self._rows else np.array([0.0])

        def curve(name: str) -> np.ndarray:
            vals = (
                np.array([r[1].get(name, np.nan) for r in self._rows])
                if self._rows
                else np.zeros(1)
            )
            ok = ~np.isnan(vals)
            if not ok.any():
                return np.zeros(mix.n)
            return np.interp(mix.t, times[ok], vals[ok])

        out_dir = Path(os.environ.get("AUTOMAT_SONIC_DIR", tempfile.gettempdir()))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"sonic_{type(self).__name__}.wav"
        if song:
            from funk import Song

            self.funk(mix, curve, self._events, Song(mix))
            mix.finish(out, gain=SONG_GAIN)
        else:
            score(mix, curve, self._events)
            mix.finish(out)
        self.add_sound(str(out), time_offset=-total)
