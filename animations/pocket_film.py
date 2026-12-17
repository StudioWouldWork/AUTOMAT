"""How you learn the funk is how you learn anything.

One learner, one band, and a few words when they help. Each element shows
when it is explained and recedes after (see SHOW and CAPTIONS). The band
plays; the learner hears each bar, is surprised, learns, and joins in once a
part pays for itself. The picture and the music both come from
`automat.pocket.simulate`, bar by bar:

  the grid       seven rows (kick, snare, hat, bass, clav, horn, shaker), sixteen
                 steps; the one is the left column. Faint fill is what the
                 learner expects; a bright square is what the band plays; a red
                 ring is a surprise (an unexpected hit, or an expected one that
                 did not come).
  the learner    white dots inside the cells it plays. They sit off the beat at
                 first and slide into the middle of the cell: the pocket.
  row lights     a row's light turns on when the learner keeps that part as its
                 own (keep or drop). The shaker's never does: it is noise.
  the tank       uncertainty (orange). Gold drops fall in from the grid when the
                 band changes section: new uncertainty from the world. Teal drops
                 leave the tank for the row lights: what was learned. The dashed
                 line is the noise floor no learning removes.
  chords         the strip on top: the band's chord each bar, and above it the
                 chord the learner expected. Red when it guessed wrong.
  pressure       the gold bar on the right fills while nothing new is learned;
                 when it is full the learner calls the change and the band moves.
  the clock      the band's beat and the learner's, two beads that come together.

    PYTHONPATH=../src:. manim -qh pocket_film.py PocketPart0
    ./render_pocket.sh -qh
"""

from __future__ import annotations

import os

import numpy as np
from funk import (
    BAR,
    E1,
    E3,
    E4,
    STEP,
    bass,
    bell,
    clav,
    hat,
    horn,
    kick,
    riser,
    semi,
    shaker,
    snare,
)
from laws import CREATED, DIM, FLOOR, FORGOT, INK, LEARNED, MONO, SANS, SURPRISE
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Circle,
    DashedLine,
    Dot,
    Line,
    Rectangle,
    Scene,
    Square,
    Text,
    Triangle,
    ValueTracker,
    VGroup,
    always_redraw,
    linear,
)
from sonify import SR, Mix

from automat.pocket import INSTRUMENTS, NOISE, STEPS, simulate

STATES = simulate()
N = len(STATES)
ROW_COLORS = (FORGOT, INK, "#8b949e", LEARNED, SURPRISE, CREATED, "#6e7681")
CHORD_COLORS = {0: "#58a6ff", 5: "#3fb950", 7: "#d29922", 10: "#bc8cff", 3: "#f778ba"}
CELL, GAP = 0.40, 0.46
GRID_C = np.array([0.7, 0.1, 0])
U_MAX = 112.0
TAIL = 4  # bars after the last state: the one, the ring-out, the last word

# where the parts split, so they can render in parallel
PARTS = [(0, 14), (14, 28), (28, 41), (41, N + TAIL)]


def cell_pos(r, c):
    x0 = GRID_C[0] - (STEPS - 1) * GAP / 2
    y0 = GRID_C[1] + (len(INSTRUMENTS) - 1) * GAP / 2
    return np.array([x0 + c * GAP, y0 - r * GAP, 0])


def chord_color(root):
    return CHORD_COLORS.get(root % 12, INK)


def ramp(points):
    """Opacity over song time (bars), from (bar, opacity) keyframes."""
    xs, ys = zip(*points, strict=True)
    return lambda x: float(np.interp(x, xs, ys))


def window(start, end, fade=0.35):
    return ramp([(start, 0), (start + fade, 1), (end - fade, 1), (end, 0)])


# The first bar each row is heard: a row is drawn only once its player enters,
# so the screen starts with the one and the hat and fills up with the band.
FIRST_HEARD = [next(s.bar for s in STATES if s.played[r].any()) for r in range(len(INSTRUMENTS))]

# Each element has its moment: it comes in when it is explained, stays while it
# matters, and goes when the groove can carry it. Trust the watcher.
SHOW = {
    "tank": ramp([(6.2, 0), (6.7, 1), (12, 1), (13, 0), (36.1, 0), (36.6, 1), (42, 1), (43, 0)]),
    "lights": ramp([(9.5, 0), (10, 1), (16, 1), (17, 0.35)]),
    "chords": ramp(
        [(16.3, 0), (16.8, 1), (28, 1), (29, 0), (36.1, 0), (36.6, 1), (44, 1), (45, 0)]
    ),
    "clock": ramp(
        [(12.3, 0), (12.8, 1), (16, 1), (17, 0), (51, 0), (51.5, 1), (N + 1, 1), (N + 2, 0)]
    ),
    "history": ramp([(50.5, 0), (51, 1), (53.4, 1), (53.9, 0)]),
    "outro": ramp([(N + 1.4, 0), (N + 2.0, 1)]),
}
# boredom shows only while it builds
# (from the hook on: before that, the flips happen without a word)
_P = [(s.bar + 0.5, 1.0 if s.bar >= 24 and (s.pressure > 0 or s.flip) else 0.0) for s in STATES]
SHOW["pressure"] = ramp([(0, 0), *_P, (N, 0)])

SECTION_NAMES = ("the one", "groove", "hook", "chorus", "bridge", "chorus", "outro")
SECTION_STARTS = [s.bar for s in STATES if s.bar_in_section == 0]

# (from bar, to bar, words, the theorem behind them or None)
CAPTIONS = [
    (
        2.0,
        4.6,
        "Every square is a guess: will a hit land here?\nThe brighter it is, the surer you are.",
        None,
    ),
    (4.6, 6.0, "Find the one first. Everything hangs off it.", None),
    (6.3, 8.6, "New part, new surprises.\nA red ring is a hit you didn't see coming.", None),
    (
        8.6,
        10.6,
        "The tank is how unsure you are. Gold pours in from the world;\n"
        "teal drains out as you learn. The books always balance.",
        "uncertainty_ledger",
    ),
    (
        10.6,
        12.6,
        "A light comes on when a part has earned its keep.\nThen you play it too: the white dots.",
        "pattern_nucleates_iff",
    ),
    (
        12.8,
        15.6,
        "You start a little late. Your beat (teal) chases the band's (white)\n"
        "until they lock. That's the pocket.",
        "in_phase_holds_iff",
    ),
    (
        16.9,
        20.4,
        "Up top, the chords. They move slower than the drums.\n"
        "The sliver above is your guess. A red box: you guessed wrong.",
        None,
    ),
    (
        20.6,
        23.2,
        "The shaker is random. It never gets a light:\nnoise is not a lesson, however loud.",
        "noisy_tv_pays_no_fun  ·  noise_never_nucleates",
    ),
    (
        24.4,
        28.0,
        "Nothing left to learn here. The gold bar is boredom.\nWhen it fills, you call the change.",
        "stale_basin_triggers_flip",
    ),
    (28.3, 31.0, "Chorus. It comes quicker this time:\nyou kept what carries over.", None),
    (
        36.3,
        39.2,
        "Take it to the bridge. New key, new beat,\nand the tank fills right back up.",
        "flip_to_a_gap_pays",
    ),
    (
        39.5,
        42.4,
        "That's not a step back. That's where the fun is:\nsurprise you can learn your way out of.",
        None,
    ),
    (44.0, 47.0, "Every learner is a teacher.\nWhat you keep, you play back into the room.", None),
    (48.3, 50.5, "Chorus again. Barely a surprise left: you know it.", None),
    (
        51.0,
        53.4,
        "The whole song as surprise: a spike at every new part,\nebbing as you learn it.",
        None,
    ),
    (
        53.6,
        N + 0.25,
        "Nothing surprises you any more. Nothing needs saying.",
        "grounded_equilibrium_needs_no_words",
    ),
    (N + 0.25, N + 1.5, "Everybody on the one.", None),
]


def words(s, size=24, color=INK, font=SANS):
    return Text(s, font=font, font_size=size, color=color, line_spacing=0.9)


class PocketBase(Scene):
    start, end = 0, N + TAIL

    def construct(self):
        t = ValueTracker(float(self.start))  # song time, in bars

        def now():
            return t.get_value()

        def state(i=None):
            i = int(np.floor(now())) if i is None else i
            return STATES[min(max(i, 0), N - 1)]

        def frac():
            return now() % 1.0

        def ended():
            return now() >= N

        def shown(make, key):
            """Redraw `make` faded by SHOW[key]; nothing at all while hidden."""

            def draw():
                a = SHOW[key](now())
                if a <= 0.01:
                    return VGroup()
                return make().fade(1 - a)

            return always_redraw(draw)

        def row_in(r):
            return float(np.clip((now() - FIRST_HEARD[r]) / 0.4, 0, 1))

        # ---- the grid: rows come in with their players
        def grid():
            g = VGroup()
            s = state()
            head = frac() * STEPS
            for r in range(len(INSTRUMENTS)):
                a = row_in(r)
                if a <= 0:
                    continue
                row = VGroup()
                for c in range(STEPS):
                    p = s.belief[r, c] if not ended() else STATES[-1].belief[r, c]
                    sq = Square(CELL, stroke_width=1, stroke_color=DIM, stroke_opacity=0.35)
                    sq.set_fill(ROW_COLORS[r], 0.03 + 0.7 * p**2)
                    row.add(sq.move_to(cell_pos(r, c)))
                    if ended():
                        continue
                    since = head - c
                    if 0 <= since < 4 and s.played[r, c]:
                        hit = Square(CELL * 0.82, stroke_width=0)
                        hit.set_fill(ROW_COLORS[r], 1.0 - since / 4)
                        row.add(hit.move_to(cell_pos(r, c)))
                    if 0 <= since < 3 and s.cell_surprise[r, c] > 1.6:
                        ring = Square(CELL * (1.05 + 0.25 * since / 3), stroke_width=3)
                        ring.set_stroke(FORGOT, 1.0 - since / 3)
                        row.add(ring.move_to(cell_pos(r, c)))
                    if s.plays[r, c] and 0 <= since < 6:
                        off = s.phase / np.pi * 0.45 * CELL
                        dot = Dot(cell_pos(r, c) + RIGHT * off, radius=0.07, color=INK)
                        row.add(dot.set_opacity(1.0 - since / 6))
                g.add(row.fade(1 - a))
            return g

        def row_names():
            g = VGroup()
            for r, name in enumerate(INSTRUMENTS):
                # bright as the player walks in, then quiet
                a = row_in(r) * (1 - 0.65 * np.clip((now() - FIRST_HEARD[r] - 3) / 1.0, 0, 1))
                if a <= 0.01:
                    continue
                w = words(name, 17, ROW_COLORS[r])
                w.move_to(cell_pos(r, 0) + LEFT * 0.85, aligned_edge=RIGHT)
                g.add(w.set_opacity(a))
            return g

        one = Triangle(color=INK, fill_opacity=1).scale(0.09).rotate(np.pi)
        one.move_to(cell_pos(0, 0) + UP * 0.42)
        one_word = words("the one", 17).next_to(one, UP, buff=0.08)
        one_word.add_updater(lambda m: m.set_opacity(window(4.4, 6.3)(now())))

        def playhead():
            x = cell_pos(0, 0)[0] - GAP / 2 + frac() * STEPS * GAP
            top = cell_pos(0, 0)[1] + GAP / 2
            bot = cell_pos(len(INSTRUMENTS) - 1, 0)[1] - GAP / 2
            ln = Line([x, top, 0], [x, bot, 0], color=INK, stroke_width=2)
            return ln.set_opacity(0 if ended() else 0.6)

        # ---- row lights: the parts the learner has kept
        def lights():
            g = VGroup()
            s = state() if not ended() else STATES[-1]
            for r in range(len(INSTRUMENTS)):
                if row_in(r) <= 0:
                    continue
                pos = cell_pos(r, 0) + LEFT * 0.4
                ring = Circle(radius=0.1, color=ROW_COLORS[r], stroke_width=2)
                on = bool(s.kept[r]) and bool(s.played[r].any()) and r != NOISE
                ring.set_fill(ROW_COLORS[r], 0.9 if on else 0.0)
                g.add(ring.move_to(pos))
            return g

        # ---- the tank
        tank_c = np.array([-5.6, -0.2, 0])
        tank_w, tank_h = 1.1, 3.4

        def u_now():
            if ended():
                return STATES[-1].uncertainty - STATES[-1].learned
            s, f = state(), frac()
            return s.uncertainty - f * (s.learned - s.forgotten)

        def tank():
            s = state()
            g = VGroup(
                Rectangle(width=tank_w, height=tank_h, color=INK, stroke_width=2).move_to(tank_c)
            )
            h = np.clip(u_now() / U_MAX, 0.002, 1) * tank_h
            r = Rectangle(width=tank_w - 0.06, height=h, stroke_width=0).set_fill(SURPRISE, 0.6)
            g.add(r.move_to(tank_c + DOWN * (tank_h - h) / 2))
            if s.floor > 0:
                y = tank_c[1] - tank_h / 2 + s.floor / U_MAX * tank_h
                g.add(
                    DashedLine(
                        [tank_c[0] - tank_w / 2, y, 0], [tank_c[0] + tank_w / 2, y, 0], color=FLOOR
                    )
                )
            if ended():
                return g
            f = frac()
            if s.created > 0.5 and f < 0.5:
                changed = [r for r in range(len(INSTRUMENTS)) if s.played[r].any()]
                for k, r in enumerate(changed):
                    a = cell_pos(r, 0) + LEFT * 0.4
                    b = tank_c + UP * tank_h / 2
                    u = np.clip(f * 2 - k * 0.05, 0, 1)
                    g.add(Dot(a + (b - a) * u, radius=0.07, color=CREATED).set_opacity(1 - u * 0.5))
            n = int(np.clip(s.learned / 4, 0, 6))
            for k in range(n):
                u = (f * 1.5 - k * 0.12) % 1.0
                r = k % (len(INSTRUMENTS) - 1)
                a = tank_c + RIGHT * tank_w / 2
                b = cell_pos(r, 0) + LEFT * 0.4
                g.add(Dot(a + (b - a) * u, radius=0.05, color=LEARNED).set_opacity(0.9 - 0.6 * u))
            return g

        tank_words = VGroup(
            words("how unsure\nyou are", 17, SURPRISE),
        ).next_to(tank_c + DOWN * tank_h / 2, DOWN, buff=0.15)
        tank_words.add_updater(lambda m: m.set_opacity(window(6.7, 12.6)(now())))

        # ---- chords on top
        def chords():
            g = VGroup()
            i = int(np.floor(now()))
            for k in range(-3, 5):
                j = i + k
                if j < 0 or j >= N:
                    continue
                s = STATES[j]
                x = GRID_C[0] + (k - frac()) * 0.95
                if abs(x - GRID_C[0]) > 3.8:
                    continue
                y = 3.0
                box = Rectangle(width=0.8, height=0.32, stroke_width=0)
                box.set_fill(chord_color(s.chord), 0.85 if k <= 0 else 0.25)
                g.add(box.move_to([x, y, 0]))
                guess = Rectangle(width=0.8, height=0.14, stroke_width=0)
                guess.set_fill(chord_color(s.predicted_chord), 0.8 if k <= 0 else 0.0)
                g.add(guess.move_to([x, y + 0.32, 0]))
                if k <= 0 and s.predicted_chord % 12 != s.chord % 12:
                    g.add(
                        Rectangle(width=0.86, height=0.55, color=FORGOT, stroke_width=2).move_to(
                            [x, y + 0.08, 0]
                        )
                    )
            now_line = Line([GRID_C[0], 2.7, 0], [GRID_C[0], 3.6, 0], color=INK, stroke_width=1.5)
            g.add(now_line.set_opacity(0.5))
            return g

        chord_words = VGroup(
            words("your guess", 15, DIM).move_to([-3.35, 3.32, 0], aligned_edge=RIGHT),
            words("the band's chord", 15, DIM).move_to([-3.35, 3.0, 0], aligned_edge=RIGHT),
        )
        chord_words.add_updater(lambda m: m.set_opacity(window(16.8, 23.0)(now())))

        # ---- boredom and the pocket clock on the right
        p_c = np.array([5.9, -0.2, 0])

        def pressure():
            s = state()
            g = VGroup(Rectangle(width=0.35, height=2.4, color=DIM, stroke_width=1.5).move_to(p_c))
            lvl = 0 if ended() else min(s.pressure / 3, 1)
            h = max(lvl * 2.4, 0.001)
            g.add(
                Rectangle(width=0.31, height=h, stroke_width=0)
                .set_fill(CREATED, 0.9)
                .move_to(p_c + DOWN * (2.4 - h) / 2)
            )
            if s.flip and not ended():
                g.add(Circle(radius=0.3 + 0.4 * frac(), color=CREATED).move_to(p_c + UP * 1.6))
            return g

        bored_words = words("boredom", 17, CREATED).next_to(p_c + DOWN * 1.2, DOWN, buff=0.15)
        bored_words.add_updater(lambda m: m.set_opacity(window(24.6, 28.3)(now())))

        clock_c = np.array([5.0, 2.5, 0])

        def clock():
            s = state() if not ended() else STATES[-1]
            ang = np.pi / 2 - 2 * np.pi * (frac() * 4 % 1)  # once a beat
            band = clock_c + 0.45 * np.array([np.cos(ang), np.sin(ang), 0])
            a2 = ang - s.phase * 0.5
            me = clock_c + 0.45 * np.array([np.cos(a2), np.sin(a2), 0])
            return VGroup(
                Circle(radius=0.45, color=DIM, stroke_width=1).move_to(clock_c),
                Dot(band, radius=0.09, color=INK),
                Dot(me, radius=0.07, color=LEARNED),
            )

        clock_words = words("the pocket", 17).next_to(clock_c + DOWN * 0.45, DOWN, buff=0.15)
        clock_words.add_updater(lambda m: m.set_opacity(window(12.8, 16.2)(now())))

        # ---- the whole song's surprise, shown once near the end
        def history():
            g = VGroup()
            w = 11.0 / N
            for j in range(N):
                s = STATES[j]
                x = -5.5 + j * w
                h = s.uncertainty / U_MAX * 0.9
                bar_ = Rectangle(width=w * 0.8, height=max(h, 0.01), stroke_width=0)
                bar_.set_fill(SURPRISE, 0.7)
                g.add(bar_.move_to([x, -3.55 + h / 2, 0]))
                hf = s.floor / U_MAX * 0.9
                if hf > 0:
                    fl = Rectangle(width=w * 0.8, height=hf, stroke_width=0).set_fill(FLOOR, 0.9)
                    g.add(fl.move_to([x, -3.55 + hf / 2, 0]))
            return g

        # ---- words: section names, one caption at a time, the theorem behind it
        heads = VGroup()
        for k, b0 in enumerate(SECTION_STARTS):
            h = words(SECTION_NAMES[k].upper(), 22, DIM).to_corner(LEFT + UP, buff=0.4)
            h.add_updater(lambda m, b0=b0: m.set_opacity(window(b0 + 0.05, b0 + 2.6)(now())))
            heads.add(h)

        caps = VGroup()
        for a, b, s, thm in CAPTIONS:
            c = VGroup(words(s, 24))
            if thm:
                c.add(words(thm, 15, LEARNED, MONO))
            c.arrange(DOWN, buff=0.14).move_to([GRID_C[0], -2.25, 0])
            c.add_updater(lambda m, a=a, b=b: m.set_opacity(window(a, b)(now())))
            caps.add(c)

        title = words("How you learn the funk\nis how you learn anything.", 44).move_to(
            [0.7, -2.3, 0]
        )
        title.add_updater(lambda m: m.set_opacity(ramp([(0, 1), (1.6, 1), (2.0, 0)])(now())))

        backdrop = Rectangle(width=16, height=10, stroke_width=0).set_fill("#0e1116", 1)
        backdrop.add_updater(lambda m: m.set_fill(opacity=0.88 * SHOW["outro"](now())))
        end = words("How you learn the funk\nis how you learn anything.", 48)
        end.add_updater(lambda m: m.set_opacity(SHOW["outro"](now())))

        self.add(
            always_redraw(grid),
            always_redraw(row_names),
            one,
            one_word,
            always_redraw(playhead),
            shown(lights, "lights"),
            shown(tank, "tank"),
            tank_words,
            shown(chords, "chords"),
            chord_words,
            shown(pressure, "pressure"),
            bored_words,
            shown(clock, "clock"),
            clock_words,
            shown(history, "history"),
            heads,
            caps,
            title,
            backdrop,
            end,
        )
        for _ in range(self.start, self.end):
            self.play(t.animate.increment_value(1), run_time=BAR, rate_func=linear)


for _i, (_a, _b) in enumerate(PARTS):
    globals()[f"PocketPart{_i}"] = type(f"PocketPart{_i}", (PocketBase,), {"start": _a, "end": _b})


# --------------------------------------------------------------------------
# the music, from the same states
# --------------------------------------------------------------------------

DORIAN_CHORD = (0, 3, 7, 10, 14)


def pocket_song(states=STATES) -> Mix:
    """The band plays the section; the learner (panned right) plays the parts
    it has kept, off by its phase, on the chord it expects."""
    mix = Mix((len(states) + TAIL) * BAR)
    rng = np.random.default_rng(3)

    def hit(t, sample, pan=0.0):
        if 0 <= t < mix.n / SR:
            mix.add(sample, pan, int(t * SR))

    for s in states:
        t0 = s.bar * BAR
        root = s.chord
        guess = s.predicted_chord
        late = s.phase / np.pi * 0.45 * STEP
        for c in range(STEPS):
            t = t0 + c * STEP
            pl = s.played[:, c]
            one = 1.25 if c == 0 else 1.0
            if pl[0]:
                hit(t, kick(one))
            if pl[1]:
                hit(t, snare(0.9, seed=c))
            if pl[2]:
                hit(t, hat(0.5 if c % 4 else 0.7, seed=c), pan=0.3)
            if pl[3]:
                n = root + (12 if c in (2, 14) else 0)
                hit(t, bass(semi(E1, n), 0.9))
            if pl[4]:
                n = root + DORIAN_CHORD[(c // 3) % 4] + 12
                hit(t, clav(semi(E3, n), 0.7), pan=-0.3)
            if pl[5]:
                hit(t, horn([semi(E3, root + d) for d in DORIAN_CHORD[:4]], 0.8), pan=-0.2)
            if pl[NOISE]:
                hit(t, shaker(0.5, seed=int(rng.integers(1000))), pan=0.5)
            # the learner, playing what it has kept, where it expects it
            me = s.plays[:, c]
            tm = t + late
            if me[0]:
                hit(tm, kick(0.5 * one), pan=0.6)
            if me[1]:
                hit(tm, snare(0.4, seed=c + 50), pan=0.6)
            if me[2]:
                hit(tm, hat(0.35, seed=c + 50), pan=0.7)
            if me[3]:
                hit(tm, bass(semi(E1, guess + 12), 0.5), pan=0.6)
            if me[4]:
                hit(tm, clav(semi(E4, guess + DORIAN_CHORD[(c // 3) % 4]), 0.45), pan=0.7)
            if me[5]:
                hit(tm, bell(semi(E4, guess + 7), 0.5), pan=0.6)
        if s.flip:
            # the learner calls the change: a fill into the next section
            for c in range(8, 16):
                hit(t0 + c * STEP, snare(0.3 + 0.06 * (c - 8), seed=c))
            hit(t0, riser(BAR, 0.8))
    # the one, everybody, then it rings
    t_end = len(states) * BAR
    last = states[-1]
    hit(t_end, kick(1.3))
    hit(t_end, bass(semi(E1, last.chord), 1.3, dur=0.9))
    hit(t_end, horn([semi(E3, last.chord + d) for d in DORIAN_CHORD], 1.3, dur=0.8))
    hit(t_end, clav(semi(E4, last.chord + 7), 1.0))
    hit(t_end, hat(1.0, open_=True))
    return mix


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("media", "pocket.wav")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pocket_song().finish(__import__("pathlib").Path(out), gain=0.55)
    print(out, (N + TAIL) * BAR, "s")
