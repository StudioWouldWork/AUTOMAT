"""Two scenes that exist only in the song: the intro that finds the one, and
the chorus with the hook. See funk.py for the music and STORYBOARD.md for the
running order.

    AUTOMAT_SONG=1 AUTOMAT_WORDLESS=1 manim -qh song.py TheOne
"""

import numpy as np
from funk import BAR, E1, E4, bass, clav, hat, horn, kick, semi
from laws import CREATED, DIM, FLOOR, FORGOT, INK, LEARNED, RULE, SURPRISE
from manim import (
    DOWN,
    Axes,
    Circle,
    Dot,
    Line,
    Scene,
    ValueTracker,
    VGroup,
    always_redraw,
    linear,
)
from sonify import Sonic

# the players, each played as a drum: (colour, starting step out of 16)
PLAYERS = ((FORGOT, 5), (CREATED, 11), (LEARNED, 3), (SURPRISE, 13), (RULE, 9))


class TheOne(Sonic, Scene):
    """Intro, no words. A clock of sixteen steps; the hand goes round once a
    bar. Five players each hit once a bar, each at its own step, and every bar
    they move closer to the top, the one, until they all land on it."""

    bars = 8

    def construct(self):
        self.sonic_setup()
        R = 2.6
        ring = Circle(radius=R, color=DIM, stroke_width=1.5, stroke_opacity=0.5)
        ticks = VGroup()
        for s in range(16):
            a = np.pi / 2 - 2 * np.pi * s / 16
            d = np.array([np.cos(a), np.sin(a), 0])
            w = 6 if s == 0 else (3 if s % 4 == 0 else 1.5)
            ticks.add(Line(d * (R - 0.15), d * (R + 0.15), color=INK, stroke_width=w))
        conv = ValueTracker(0.0)  # 0: scattered, 1: all on the one
        clock = ValueTracker(0.0)  # in bars

        def pos(start):
            step = round(start * (1 - conv.get_value())) % 16
            a = np.pi / 2 - 2 * np.pi * step / 16
            return step, np.array([np.cos(a), np.sin(a), 0])

        def players():
            g = VGroup()
            hand_step = (clock.get_value() % 1) * 16
            for k, (col, start) in enumerate(PLAYERS):
                step, d = pos(start)
                near = max(0.0, 1 - abs(((hand_step - step + 8) % 16) - 8) / 1.2)
                r = R - 0.55 - 0.35 * k
                g.add(
                    Dot(d * r, radius=0.12 + 0.12 * near, color=col).set_opacity(0.5 + 0.5 * near)
                )
            return g

        def hand():
            a = np.pi / 2 - 2 * np.pi * (clock.get_value() % 1)
            return Line(
                [0, 0, 0], R * 0.95 * np.array([np.cos(a), np.sin(a), 0]), color=INK, stroke_width=2
            )

        dots = always_redraw(players)
        hnd = always_redraw(hand)
        self.track("conv", conv.get_value)
        self.add(ring, ticks, dots, hnd)
        for b in range(self.bars):
            target = min(1.0, (b + 1) / (self.bars - 2))
            self.play(
                clock.animate.increment_value(1),
                conv.animate.set_value(target),
                run_time=BAR,
                rate_func=linear,
            )
        self.sonic_finish(lambda *a: None)

    @staticmethod
    def funk(mix, curve, events, song):
        conv = curve("conv")
        sounds = (
            lambda: kick(1.0),
            lambda: horn([semi(E4 / 2, c) for c in (0, 7, 10)], 0.9),
            lambda: bass(E1 * 2, 1.0),
            lambda: clav(semi(E4, 7), 1.0),
            lambda: hat(1.0, open_=True),
        )
        for b in range(song.bars):
            c = float(conv[min(int(b * BAR * 44100), mix.n - 1)])
            for (_, start), make in zip(PLAYERS, sounds, strict=True):
                step = round(start * (1 - c)) % 16
                song.hit(song.at(b, step), make(), pan=0.0)
            if c >= 0.999:
                song.the_one(b)


class Chorus(Sonic, Scene):
    """Chorus, no words: fun is the drop in surprise. The curve falls to its
    floor and the area it clears fills in, while the hook plays: the hook is
    the rule the song keeps."""

    bars = 8

    def construct(self):
        self.sonic_setup()
        ax = Axes(
            x_range=[0, 10, 1],
            y_range=[0, 5, 1],
            x_length=9,
            y_length=4,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(DOWN * 0.3)
        floor = 1.0

        def f(t):
            return floor + 3.4 * np.exp(-0.55 * t)

        x = ValueTracker(0.01)
        curve = always_redraw(
            lambda: ax.plot(f, x_range=[0, x.get_value()], color=SURPRISE, stroke_width=5)
        )
        area = always_redraw(
            lambda: ax.get_area(
                ax.plot(f, x_range=[0, x.get_value()]),
                x_range=[0, x.get_value()],
                bounded_graph=ax.plot(lambda t: floor, x_range=[0, x.get_value()]),
                color=LEARNED,
                opacity=0.35,
            )
        )
        fl = ax.plot(lambda t: floor, x_range=[0, 10], color=FLOOR)
        beat = ValueTracker(0.0)
        pulse = always_redraw(
            lambda: Dot(
                ax.c2p(10, floor),
                radius=0.08 + 0.12 * np.exp(-((beat.get_value() % 1) * 8)),
                color=INK,
            )
        )
        self.add(ax, fl, curve, area, pulse)
        self.play(
            x.animate.set_value(10),
            beat.animate.set_value(self.bars - 2),
            run_time=(self.bars - 2) * BAR,
            rate_func=linear,
        )
        self.play(beat.animate.increment_value(2), run_time=2 * BAR, rate_func=linear)
        self.sonic_finish(lambda *a: None)

    @staticmethod
    def funk(mix, curve, events, song):
        for b in range(song.bars):
            song.drums(b, one=1.2)
            song.bassline(b)
            if b % 2 == 0:
                song.hook(b, gain=1.0)
                song.hook(b, gain=0.6, key=12, pan=0.5)
            for st in (0, 6, 14):
                song.stab(song.at(b, st), 0.8 if st else 1.1)
