"""Learning the pocket: a small learner that hears a funk band bar by bar.

How you learn the funk is how you learn anything. The learner holds a belief,
for every instrument and every 16th of the bar, that a hit lands there. Each
bar it is surprised by what the band plays, learns from it, and slowly
forgets. Everything the laws of learning talk about is computed here for
real, from those beliefs:

- the ledger (`uncertainty_ledger`): uncertainty next = uncertainty now -
  learned + created by the band changing section + forgotten, exactly;
- the noise floor: a shaker that hits at random, which no learning removes
  (`noisy_tv_pays_no_fun`), and which therefore never becomes a rule
  (`noise_never_nucleates`);
- keep or drop (`pattern_nucleates_iff`): a row of the groove becomes the
  learner's own once it has been heard often enough to pay for itself, and
  from then on the learner plays it;
- the slow timescale: the chord progression, learned as transitions, which
  the learner's notes follow once it can predict it (Haken's slaving);
- the pocket: the learner's timing against the band, a relative phase pulled
  in by HKB coupling (`in_phase_holds_iff`) that tightens as it predicts more;
- the flip (`stale_basin_triggers_flip`): when a section has nothing left to
  teach for a few bars, the learner calls the change ("take it to the
  bridge"), and the band moves on: new uncertainty from the world;
- the grounded equilibrium (`grounded_equilibrium_needs_no_words`): at the
  end nothing surprises it any more, and everyone lands on the one.

Plain numpy; the film (animations/pocket_film.py) draws and plays these states.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["INSTRUMENTS", "SECTIONS", "BarState", "Section", "simulate"]

INSTRUMENTS = ("kick", "snare", "hat", "bass", "clav", "horn", "shaker")
NOISE = INSTRUMENTS.index("shaker")
STEPS = 16
CHORDS = (0, 5, 7, 10)  # roots above E: E, A, B, D


def _row(s: str) -> tuple[int, ...]:
    assert len(s) == STEPS, s
    return tuple(1 if c == "x" else 0 for c in s)


# How much one hearing teaches, by where in the bar it lands: the one most,
# then beat three, the backbeat, the 8ths, the 16ths. This is the metric
# hierarchy (dynamic attending: Large and Jones, 1999), and it is why the one
# is learned first. A modelling choice, not a theorem.
METRIC = np.array(
    [1.0, 0.25, 0.4, 0.25, 0.6, 0.25, 0.4, 0.25, 0.7, 0.25, 0.4, 0.25, 0.6, 0.25, 0.4, 0.25]
)
# How loud each player is to the learner (salience). Also a modelling choice.
SALIENCE = np.array([1.0, 0.8, 0.5, 0.9, 0.6, 0.7, 0.5])


@dataclass(frozen=True)
class Section:
    name: str
    rows: dict[str, str]  # instrument -> 16 steps, 'x' a hit
    chords: tuple[int, ...]  # one root per bar, cycling
    key: int = 0  # semitones above E
    noise: bool = False  # the shaker plays at random
    min_bars: int = 4
    max_bars: int = 12

    def pattern(self) -> np.ndarray:
        p = np.zeros((len(INSTRUMENTS), STEPS))
        for name, s in self.rows.items():
            p[INSTRUMENTS.index(name)] = _row(s)
        return p


GROOVE = {
    "kick": "x.....x...x.....",
    "snare": "....x.......x...",
    "hat": "x.x.x.x.x.x.x.x.",
    "bass": "x.x...xx..x.x.x.",
}
HOOK = {"clav": "x..x..x.x..x..x."}
STABS = {"horn": "x.....x.......x."}

SECTIONS: tuple[Section, ...] = (
    Section("one", {"kick": "x...............", "hat": "x...x...x...x..."}, (0,), 0, False, 4, 6),
    Section("groove", GROOVE, (0,), 0, True, 4, 10),
    Section("hook", GROOVE | HOOK, (0, 0, 5, 5), 0, True, 6, 12),
    Section("chorus", GROOVE | HOOK | STABS, (0, 5, 7, 5), 0, True, 6, 12),
    Section(
        "bridge",
        {
            "kick": "x..x....x.x.....",
            "snare": "....x..x....x...",
            "hat": "x.x.x.x.x.x.x.x.",
            "bass": "x...x.x.x...x.x.",
            "clav": ".x..x.x..x..x.x.",
            "horn": "x.......x.......",
        },
        (0, 0, 5, 5),
        5,
        True,
        6,
        12,
    ),
    Section("chorus", GROOVE | HOOK | STABS, (0, 5, 7, 5), 0, True, 2, 8),
    Section("outro", GROOVE | HOOK | STABS, (0,), 0, False, 3, 8),
)


@dataclass
class BarState:
    bar: int
    section: int  # index into SECTIONS
    bar_in_section: int
    played: np.ndarray  # what the band played, instruments x steps
    belief: np.ndarray  # the learner's p(hit) going into this bar
    cell_surprise: np.ndarray  # bits, for what was played
    uncertainty: float  # expected surprise this bar, bits (the ledger's U)
    learned: float
    created: float  # added by the band changing section before this bar
    forgotten: float
    floor: float  # the shaker's irreducible part of U
    fun: float  # learning outside the noise row
    kept: np.ndarray  # rows the learner has made its own
    pressure: int
    flip: bool  # the learner calls the change after this bar
    chord: int  # root the band plays
    predicted_chord: int  # root the learner expects
    chord_surprise: float  # bits
    phase: float  # the learner's timing against the band, radians (0 = pocket)
    plays: np.ndarray = field(default_factory=lambda: np.zeros((len(INSTRUMENTS), STEPS)))


def _expected_surprise(truth: np.ndarray, p: np.ndarray, noise_row: bool = True) -> np.ndarray:
    """Expected bits per cell when the world hits with probability `truth`."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(truth * np.log2(p) + (1 - truth) * np.log2(1 - p))


def simulate(
    seed: int = 7,
    prior: float = 0.5,
    decay: float = 0.985,
    eps: float = 1.2,
    theta: int = 3,
    upkeep: float = 20.0,
    hkb: tuple[float, float] = (1.0, 0.1),
    phase0: float = 2.4,
) -> list[BarState]:
    rng = np.random.default_rng(seed)
    n_i = len(INSTRUMENTS)
    # one model of the band, shared across the song: when the band changes
    # section, only what changed is new
    a = np.full((n_i, STEPS), prior)
    b = np.full((n_i, STEPS), prior)
    rate = SALIENCE[:, None] * METRIC[None, :]
    chord_counts: dict[tuple[str, int, int], np.ndarray] = {}
    heard = np.zeros(n_i)  # bars each row has matched what the learner expects

    def belief(name: str = "") -> np.ndarray:
        return a / (a + b)

    def truth(sec: Section) -> np.ndarray:
        t = sec.pattern()
        if sec.noise:
            t[NOISE] = 0.5
        return t

    def U(sec: Section, p: np.ndarray) -> float:
        return float(_expected_surprise(truth(sec), p, sec.noise).sum())

    states: list[BarState] = []
    phase = phase0
    prev_chord = prev2 = 0
    prev_truth = np.zeros((n_i, STEPS))
    bar = 0
    pending_created = 0.0
    for si, sec in enumerate(SECTIONS):
        pressure = 0
        for k in range(sec.max_bars):
            name = sec.name
            p0 = belief(name)
            u0 = U(sec, p0)
            played = sec.pattern()
            if sec.noise:
                played[NOISE] = (rng.random(STEPS) < 0.5).astype(float)
            pc = np.clip(p0, 1e-4, 1 - 1e-4)
            cell = -(played * np.log2(pc) + (1 - played) * np.log2(1 - pc))
            # learn: count what was heard, weighted by where it landed
            a += rate * played
            b += rate * (1 - played)
            u1 = U(sec, belief())
            # forget: the counts relax toward the prior
            a[:] = prior + decay * (a - prior)
            b[:] = prior + decay * (b - prior)
            u2 = U(sec, belief())
            learned, forgotten = u0 - u1, u2 - u1
            noise_cells = _expected_surprise(truth(sec), p0, sec.noise)[NOISE].sum()
            noise_after = _expected_surprise(truth(sec), belief(), sec.noise)[NOISE].sum()
            fun = learned - (noise_cells - noise_after)
            floor = float(STEPS * 1.0) if sec.noise else 0.0
            # keep or drop each row: n * saved > upkeep + floor, where n counts the
            # bars this row has sounded the way it does now
            row_u = _expected_surprise(truth(sec), belief(), sec.noise).sum(axis=1)
            saved = STEPS * 1.0 - row_u  # against a coin flip on every step
            changed = (k == 0) & (truth(sec) != prev_truth).any(axis=1)
            heard[:] = np.where(changed, 1, heard + 1)
            row_floor = np.zeros(n_i)
            if sec.noise:
                row_floor[NOISE] = STEPS * 1.0
            kept = heard * saved > upkeep + row_floor
            kept[NOISE] = kept[NOISE] and not sec.noise

            # the slow timescale: chords, as transitions within the section
            chord = sec.chords[k % len(sec.chords)] + sec.key
            ck = (name, prev2, prev_chord)  # second order: where the phrase is going
            if ck not in chord_counts:
                chord_counts[ck] = np.full(12, 0.2)
            cdist = chord_counts[ck] / chord_counts[ck].sum()
            predicted = int(np.argmax(cdist))
            chord_surprise = float(-np.log2(cdist[chord % 12]))
            chord_counts[ck][chord % 12] += 1
            prev2, prev_chord = prev_chord, chord % 12

            # the pocket: HKB pull on the relative phase, stronger the more it predicts
            grip = float(kept[:NOISE].mean())
            ha, hb = hkb
            phase += grip * 0.3 * (-ha * np.sin(phase) - 2 * hb * np.sin(2 * phase))
            phase += rng.normal(0, 0.15) * (1 - grip)

            pressure = pressure + 1 if fun <= eps else 0
            done = k + 1 >= sec.min_bars and pressure >= theta
            last = k + 1 == sec.max_bars
            plays = np.where(kept[:, None], (belief(name) > 0.5).astype(float), 0.0)
            plays[NOISE] = 0.0
            states.append(
                BarState(
                    bar=bar,
                    section=si,
                    bar_in_section=k,
                    played=played,
                    belief=p0,
                    cell_surprise=cell,
                    uncertainty=u0,
                    learned=learned,
                    created=pending_created,
                    forgotten=forgotten,
                    floor=floor,
                    fun=fun,
                    kept=kept.copy(),
                    pressure=pressure,
                    flip=done or last,
                    chord=chord,
                    predicted_chord=predicted + 0,
                    chord_surprise=chord_surprise,
                    phase=float(phase),
                    plays=plays,
                )
            )
            pending_created = 0.0
            prev_truth = truth(sec)
            bar += 1
            if done or last:
                break
        # the band moves on: the world creates new uncertainty
        if si + 1 < len(SECTIONS):
            nxt = SECTIONS[si + 1]
            u_end = U(sec, belief(sec.name))
            pending_created = U(nxt, belief()) - u_end
            if nxt.key != sec.key:
                phase += 0.7  # a new feel knocks it out of the pocket a little
    return states
