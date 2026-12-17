"""The laws of learning, animated with Manim Community Edition.

Every scene animates theorems from AUTOMAT's Lean files and names them on
screen. See STORYBOARD.md for the arc. No LaTeX is needed: all text uses
Text (Pango), so `pip install manim` is enough.

    manim -qh laws.py Ledger
"""

import os
import random

import numpy as np
from funk import (
    BAR,
    BASS,
    E1,
    E3,
    E4,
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
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    AnimationGroup,
    Axes,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Flash,
    Indicate,
    Line,
    Rectangle,
    Scene,
    Square,
    Succession,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    always_redraw,
    config,
    linear,
    rate_functions,
    smooth,
)
from sonify import (
    D2,
    D4,
    D6,
    SR,
    Sonic,
    plucks_from_rises,
    semis,
    surprise_voice,
    ticks_from_phase,
)

config.background_color = "#0e1116"

SANS = "Inter"
MONO = "JetBrains Mono"

INK = "#e8e6e3"
DIM = "#7d8590"
SURPRISE = "#f0883e"  # orange: surprise
FLOOR = "#6e7681"  # grey: noise floor
LEARNED = "#39c5bb"  # teal: learned
CREATED = "#e3b341"  # gold: created by the world
FORGOT = "#f47067"  # red: forgotten
RULE = "#a371f7"  # violet: a kept rule


# AUTOMAT_WORDLESS=1 renders every word invisible: the film explains itself
# without words, and the theorem names go to an optional subtitle track.
WORDLESS = os.environ.get("AUTOMAT_WORDLESS") == "1"


def T(s, size=28, color=INK, weight="NORMAL", font=SANS):
    t = Text(s, font=font, font_size=size, color=color, weight=weight)
    if WORDLESS:
        t.set_fill(opacity=0).set_stroke(opacity=0)
    return t


def caption(s, size=30):
    return T(s, size).to_edge(UP, buff=0.45)


def theorem_tag(names, tag):
    """Bottom edge: the Lean theorem(s) this scene animates, and how new they are."""
    lines = T("  ·  ".join(names), 21, LEARNED, font=MONO)
    note = T(f"machine-checked in Lean  ·  {tag}", 16, DIM)
    g = VGroup(lines, note).arrange(DOWN, buff=0.1)
    return g.to_edge(DOWN, buff=0.25)


# --------------------------------------------------------------------------
# 0. Title
# --------------------------------------------------------------------------


class Title(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        title = T("The laws of learning", 54, weight="BOLD")
        sub = T("AUTOMAT's Lean theorems, animated", 26, DIM)
        VGroup(title, sub).arrange(DOWN, buff=0.3).move_to(UP * 0.4)
        self.play(FadeIn(title, shift=UP * 0.2), run_time=1.2)
        self.play(FadeIn(sub), run_time=0.8)
        self.wait(1.2)
        self.play(FadeOut(title), FadeOut(sub))

        ax = Axes(
            x_range=[0, 10, 1],
            y_range=[0, 5, 1],
            x_length=9,
            y_length=4,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(DOWN * 0.4)
        xl = T("time", 20, DIM).next_to(ax.x_axis, DOWN, buff=0.15).align_to(ax.x_axis, RIGHT)
        yl = T("surprise", 20, SURPRISE).next_to(ax.y_axis, UP, buff=0.15)
        floor = 1.0
        f = lambda t: floor + 3.4 * np.exp(-0.55 * t)  # noqa: E731
        curve = ax.plot(f, x_range=[0, 10], color=SURPRISE, stroke_width=5)
        fl = ax.plot(lambda t: floor, x_range=[0, 10], color=FLOOR)
        fl_label = T("noise floor", 18, FLOOR).next_to(fl, DOWN, buff=0.1).align_to(fl, RIGHT)
        area = ax.get_area(curve, x_range=[0, 10], bounded_graph=fl, color=LEARNED, opacity=0.35)

        cap = caption("Fun is the drop in surprise.")
        self.play(FadeIn(cap), Create(ax), FadeIn(xl), FadeIn(yl))
        self.play(Create(fl), FadeIn(fl_label))
        x = ValueTracker(0.0)
        on = ValueTracker(0.0)
        live = always_redraw(
            lambda: ax.plot(
                f, x_range=[0, max(x.get_value(), 0.01)], color=SURPRISE, stroke_width=5
            )
        )
        self.track("s", lambda: (f(x.get_value()) - floor) / 3.4)
        self.track("on", on.get_value)
        self.add(live)
        on.set_value(1)
        self.play(x.animate.set_value(10), run_time=2.5, rate_func=linear)
        self.remove(live)
        self.add(curve)
        self.play(FadeIn(area), run_time=1.2)
        cap2 = caption("All of it is bounded by what could be resolved.")
        self.play(Transform(cap, cap2))
        tag = theorem_tag(["fun_bounded_by_resolvable_surprise"], "known result")
        self.play(FadeIn(tag))
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        on, lvl = curve("on"), curve("s")
        level = np.where(on > 0, lvl, 1.0)
        mix.tone(D2, 0.18, harmonics=(1, 0.5, 0.3))
        surprise_voice(mix, level, amp=0.32 * np.clip(on + 0.4, 0, 1))
        plucks_from_rises(mix, level * (on > 0), sign=-1.0, step=0.18)


# --------------------------------------------------------------------------
# 1. The first law: the ledger
# --------------------------------------------------------------------------


class Ledger(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("The first law: a ledger for uncertainty")
        self.play(FadeIn(cap))

        # tank
        tank_w, tank_h = 2.6, 4.2
        tank = Rectangle(width=tank_w, height=tank_h * 0.85, color=INK, stroke_width=3).shift(
            LEFT * 2.2 + DOWN * 0.55
        )
        tank_h = tank_h * 0.85
        tank_label = T("uncertainty", 22, SURPRISE).next_to(tank, DOWN, buff=0.2)
        U_MAX = 10.0
        u = ValueTracker(7.0)

        def fill():
            h = max(u.get_value(), 0.001) / U_MAX * tank_h
            r = Rectangle(width=tank_w - 0.08, height=h, stroke_width=0)
            r.set_fill(SURPRISE, 0.55)
            r.align_to(tank, DOWN).shift(UP * 0.04)
            r.set_x(tank.get_x())
            return r

        tank_fill = always_redraw(fill)

        # learned pile
        pile_box = Rectangle(width=1.6, height=tank_h, stroke_width=0).shift(
            RIGHT * 2.8 + DOWN * 0.55
        )
        L = ValueTracker(0.0)

        def pile():
            h = max(L.get_value(), 0.001) / U_MAX * tank_h * 0.6
            r = Rectangle(width=1.5, height=h, stroke_width=0)
            r.set_fill(LEARNED, 0.7)
            r.align_to(pile_box, DOWN)
            r.set_x(pile_box.get_x())
            return r

        pile_fill = always_redraw(pile)
        pile_floor = Line(
            pile_box.get_corner(DOWN + LEFT), pile_box.get_corner(DOWN + RIGHT), color=DIM
        )
        pile_label = T("learned", 22, LEARNED).next_to(pile_floor, DOWN, buff=0.2)

        # flows
        created_src = tank.get_top() + UP * 0.55 + LEFT * 0.5
        forgot_src = pile_box.get_top() + UP * 0.2
        drain = tank.get_bottom() + RIGHT * (tank_w / 2 - 0.15) + UP * 0.15
        created_lbl = T("created by the world", 19, CREATED).next_to(created_src, LEFT, buff=0.3)
        forgot_lbl = T("forgotten", 19, FORGOT).next_to(forgot_src, UP, buff=0.1)
        pipe = Line(drain, pile_floor.get_left() + UP * 0.15 + LEFT * 0.1, color=LEARNED)

        self.play(
            Create(tank),
            FadeIn(tank_fill),
            FadeIn(tank_label),
            Create(pile_floor),
            FadeIn(pile_label),
            FadeIn(pile_fill),
        )
        self.play(FadeIn(created_lbl), FadeIn(forgot_lbl), Create(pipe))

        def drops(src, dst, color, k):
            ds = []
            for i in range(k):
                d = Dot(src + RIGHT * (0.12 * (i - k / 2)), radius=0.07, color=color)
                ds.append(d)
            return ds

        rng = random.Random(3)
        steps = [
            # learned, created, forgotten
            (1.6, 0.6, 0.0),
            (1.4, 0.4, 0.3),
            (1.2, 0.8, 0.0),
            (1.5, 0.3, 0.4),
            (1.0, 0.5, 0.2),
        ]
        ledger = T("learned = drop in uncertainty + created + forgotten", 22, INK).next_to(
            cap, DOWN, buff=0.25
        )
        self.play(FadeIn(ledger))
        self.track("u", lambda: u.get_value() / U_MAX)
        self.track("L", lambda: L.get_value() / U_MAX)
        for learned, created, forgotten in steps:
            for i in range(int(created * 5)):
                self.event("created", after=0.1 + 0.09 * i)
            for i in range(int(forgotten * 5)):
                self.event("forgotten", after=0.2 + 0.09 * i)
            anims = []
            for d in drops(created_src, tank.get_top(), CREATED, int(created * 5)):
                tgt = tank.get_center() + RIGHT * rng.uniform(-0.8, 0.8) + UP * 0.3
                anims.append(
                    Succession(FadeIn(d, run_time=0.1), d.animate.move_to(tgt).set_opacity(0))
                )
            for d in drops(forgot_src, tank.get_top(), FORGOT, int(forgotten * 5)):
                tgt = tank.get_corner(UP + RIGHT) + DOWN * 0.4 + LEFT * 0.4
                anims.append(
                    Succession(FadeIn(d, run_time=0.1), d.animate.move_to(tgt).set_opacity(0))
                )
            for d in drops(drain, drain, LEARNED, int(learned * 4)):
                anims.append(
                    Succession(
                        FadeIn(d, run_time=0.1),
                        d.animate.move_to(pile_box.get_bottom() + UP * 0.2).set_opacity(0),
                    )
                )
            self.play(
                AnimationGroup(*anims, lag_ratio=0.06),
                u.animate.increment_value(-learned + created + forgotten),
                L.animate.increment_value(learned),
                run_time=1.4,
            )
        tag = theorem_tag(
            ["uncertainty_ledger"], "framing: the identity is trivial, the naming is ours"
        )
        self.play(FadeIn(tag))
        self.wait(1.5)

        # closed world, perfect memory
        cap2 = caption("Close the world, never forget: learning runs dry")
        self.play(
            Transform(cap, cap2),
            created_lbl.animate.set_opacity(0 if WORDLESS else 0.2),
            forgot_lbl.animate.set_opacity(0 if WORDLESS else 0.2),
            FadeOut(ledger),
        )
        while u.get_value() > 0.05:
            learned = min(u.get_value(), 0.9)
            ds = drops(drain, drain, LEARNED, max(1, int(learned * 4)))
            anims = [
                Succession(
                    FadeIn(d, run_time=0.1),
                    d.animate.move_to(pile_box.get_bottom() + UP * 0.2).set_opacity(0),
                )
                for d in ds
            ]
            self.play(
                AnimationGroup(*anims, lag_ratio=0.08),
                u.animate.increment_value(-learned),
                L.animate.increment_value(learned),
                run_time=0.8,
            )
        self.wait(0.6)
        self.play(Indicate(tank, color=DIM))
        bound = T("total learned  ≤  starting uncertainty + created + forgotten", 22).next_to(
            cap, DOWN, buff=0.25
        )
        tag2 = theorem_tag(["learning_is_fed_by_the_world"], "known: entropy balance")
        self.play(FadeIn(bound), Transform(tag, tag2))
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        u, L = curve("u"), curve("L")
        # uncertainty is the middle voice; what was learned builds the bass
        surprise_voice(mix, u, amp=0.28)
        mix.tone(D2, 0.05 + 0.3 * np.clip(L, 0, 1), harmonics=(1, 0.6, 0.3, 0.15))
        # learned: plucks that climb as the pile grows, like a bottle filling
        plucks_from_rises(mix, L, root=D4, step=0.15)
        for at, kind, _ in events:
            if kind == "created":
                mix.blip(at, D6 * 1.5, 0.25, pan=-0.6)
            elif kind == "forgotten":
                mix.blip(at, D4 / 2, 0.35, pan=0.6)

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: the ledger. What is learned writes the bassline, note by note;
        uncertainty is a rough clavinet that thins as it drains; the world's new
        uncertainty is open hats, forgetting is ghost notes. Close the world and
        the clav runs out, leaving a finished bassline: learning ran dry."""
        u, L = curve("u"), curve("L")
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            song.drums(b, hat_g=0.7)
            n = int(round(np.clip(L[i] * 1.4, 0, 1) * len(BASS)))
            song.bassline(b, notes=BASS[: max(n, 1)])
            chops = (2, 5, 8, 11, 14)
            for st in chops[: int(round(np.clip(u[i] * 1.6, 0, 1) * len(chops)))]:
                song.hit(song.at(b, st), clav(semi(E4, 7), 0.8, rough=float(u[i])), pan=-0.3)
        for at, kind, _ in events:
            if kind == "created":
                song.hit(song.q(at), hat(0.9, open_=True, seed=int(at * 100)), pan=-0.6)
            elif kind == "forgotten":
                song.hit(song.q(at), snare(0.25, seed=int(at * 100)), pan=0.6)


# --------------------------------------------------------------------------
# 3. The dark room
# --------------------------------------------------------------------------


class DarkRoom(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("The dark room: paid for learning nothing")
        self.play(FadeIn(cap))

        # the world strip: noisy on the left, quiet on the right
        strip = VGroup()
        rng = np.random.default_rng(1)
        n = 40
        for i in range(n):
            noise = 1 - i / (n - 1)
            for j in range(4):
                sq = Square(side_length=0.25, stroke_width=0)
                g = rng.uniform(0.15, 0.95) * noise + 0.12 * (1 - noise)
                sq.set_fill(INK, g)
                sq.move_to(LEFT * 5 + RIGHT * i * 0.25 + UP * (1.9 - j * 0.25))
                strip.add(sq)
        noisy_lbl = T("noisy place", 18, DIM).next_to(strip, DOWN, buff=0.1).align_to(strip, LEFT)
        quiet_lbl = T("quiet place", 18, DIM).next_to(strip, DOWN, buff=0.1).align_to(strip, RIGHT)
        robot = Circle(radius=0.17, color=LEARNED, fill_opacity=1).move_to(
            strip.get_left() + UP * 0.0
        )
        robot.align_to(strip, UP).shift(UP * 0.3)

        ax = Axes(
            x_range=[0, 10, 1],
            y_range=[0, 5, 1],
            x_length=7,
            y_length=2.6,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(DOWN * 1.6 + LEFT * 2.2)
        yl = T("surprise", 18, SURPRISE).next_to(ax.y_axis, UP, buff=0.1)
        gap = 0.8
        floor_f = lambda t: 3.6 - 2.8 * (1 / (1 + np.exp(-(t - 5) * 1.1)))  # noqa: E731
        t = ValueTracker(0.0)  # where the robot is
        drawn = ValueTracker(0.0)  # how much of the trace is drawn
        floor_curve = always_redraw(
            lambda: ax.plot(floor_f, x_range=[0, max(drawn.get_value(), 0.01)], color=FLOOR)
        )
        surp_curve = always_redraw(
            lambda: ax.plot(
                lambda x: floor_f(x) + gap,
                x_range=[0, max(drawn.get_value(), 0.01)],
                color=SURPRISE,
                stroke_width=5,
            )
        )
        floor_lbl = T("floor", 16, FLOOR).next_to(ax.c2p(0, floor_f(0)), LEFT, buff=0.1)
        cursor = always_redraw(
            lambda: Dot(ax.c2p(t.get_value(), floor_f(t.get_value()) + gap), radius=0.08, color=INK)
        )
        gap_lbl = T("gap above the floor never shrinks:\nnothing is learned", 16, SURPRISE).move_to(
            ax.c2p(7.6, 3.4)
        )

        # meter
        meter_x = RIGHT * 4.2 + DOWN * 1.1
        fun = ValueTracker(0.0)
        meter_title = T("fun paid", 22, INK).move_to(meter_x + UP * 1.35)
        base = Line(meter_x + LEFT * 0.9, meter_x + RIGHT * 0.9, color=DIM).shift(DOWN * 0.2)

        def bar(value, color, x_off):
            h = abs(value) * 0.45 + 0.001
            r = Rectangle(width=0.55, height=h, stroke_width=0).set_fill(color, 0.85)
            r.move_to(base.get_center() + RIGHT * x_off)
            if value >= 0:
                r.align_to(base, DOWN).shift(UP * 0.0)
                r.shift(UP * h / 2 - UP * 0)
                r.move_to([base.get_center()[0] + x_off, base.get_center()[1] + h / 2, 0])
            else:
                r.move_to([base.get_center()[0] + x_off, base.get_center()[1] - h / 2, 0])
            return r

        real_bar = always_redraw(lambda: bar(0.0, LEARNED, -0.45))
        floor_bar = always_redraw(lambda: bar(fun.get_value(), FLOOR, 0.45))
        real_lbl = (
            T("real\nlearning", 15, LEARNED).next_to(base, DOWN, buff=0.15).shift(LEFT * 0.45)
        )
        floor_lbl2 = T("floor\ndrop", 15, FLOOR).next_to(base, DOWN, buff=0.15).shift(RIGHT * 0.45)
        fun_num = always_redraw(
            lambda: T(f"{fun.get_value():+.1f}", 26, SURPRISE).move_to(meter_x + UP * 0.9)
        )

        self.play(FadeIn(strip), FadeIn(noisy_lbl), FadeIn(quiet_lbl), FadeIn(robot))
        self.play(Create(ax), FadeIn(yl), FadeIn(floor_lbl))
        self.add(floor_curve, surp_curve, cursor)
        self.play(
            FadeIn(meter_title),
            Create(base),
            FadeIn(real_bar),
            FadeIn(floor_bar),
            FadeIn(real_lbl),
            FadeIn(floor_lbl2),
            FadeIn(fun_num),
        )

        self.track("floor", lambda: floor_f(t.get_value()) / 3.6)
        self.track("fun", fun.get_value)
        x0, x1 = strip.get_left()[0] + 0.15, strip.get_right()[0] - 0.15
        robot.add_updater(lambda m: m.set_x(x0 + (x1 - x0) * t.get_value() / 10))
        self.play(
            t.animate.set_value(10),
            drawn.animate.set_value(10),
            fun.animate.set_value(floor_f(0) - floor_f(10)),
            run_time=5,
            rate_func=linear,
        )
        self.play(FadeIn(gap_lbl))
        split = T("fun = real learning + (old floor − new floor)", 22).next_to(cap, DOWN, buff=0.2)
        tag = theorem_tag(
            ["trajectory_fun_splits", "dark_room_pays"],
            "looks new: an exact split of the dark-room bias",
        )
        self.play(FadeIn(split), FadeIn(tag))
        self.wait(2)

        # walk back into the unknown: charged
        cap2 = caption("…and charged for walking into the unknown")
        self.play(Transform(cap, cap2), fun.animate.set_value(0.0))
        self.play(
            t.animate.set_value(0.0),
            fun.animate.set_value(-(floor_f(0) - floor_f(10))),
            run_time=4,
            rate_func=linear,
        )
        self.wait(0.8)

        # the fix: per region
        cap3 = caption("Measure fun per place, and both walks pay zero")
        fix = T("fun per region  ≤  what each region could resolve", 22).move_to(split)
        tag3 = theorem_tag(
            ["fun_bounded_by_regions"], "known idea (Oudeyer et al. 2007), now machine-checked"
        )
        self.play(
            Transform(cap, cap3),
            Transform(split, fix),
            Transform(tag, tag3),
            fun.animate.set_value(0.0),
        )
        self.play(Indicate(fun_num, color=LEARNED))
        self.wait(2.5)
        robot.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        fl = curve("floor")
        # the floor is hiss: loud in the noisy place, quiet in the quiet one
        mix.hiss(0.05 + 0.4 * fl**2)
        # surprise falls with the floor, but the gap above it never closes, so
        # the voice never stops beating: nothing is being learned
        f = D4 * 2 ** (fl * 1.0)
        mix.tone(f, 0.3, rough=np.full(mix.n, 0.7))
        # the fun meter, heard: a pluck per tick of unearned fun
        plucks_from_rises(mix, curve("fun") / 3, root=D6 / 2, step=0.25, gain=0.3)
        plucks_from_rises(mix, curve("fun") / 3, root=D4 / 2, step=0.25, gain=0.3, sign=-1)

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: the dark room. The noise floor is a shaker on every 16th, loud
        in the noisy place. The clav riff drops in pitch with the floor but stays
        detuned against itself the whole way: nothing is learned. The bell on the
        one is the fun meter paying out anyway."""
        fl, fun = curve("floor"), curve("fun")
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            j = min(int((b + 1) * BAR * 44100), mix.n - 1)
            song.drums(b)
            song.bassline(b, 0.8)
            for st in range(16):
                song.hit(song.at(b, st), shaker(0.2 + 1.3 * fl[i] ** 2, seed=st + b), pan=0.5)
            for st in (2, 5, 10, 13):
                song.hit(song.at(b, st), clav(semi(E4, round(7 * fl[i])), 0.9, rough=0.7), -0.4)
            paid = fun[j] - fun[i]
            if abs(paid) > 0.05:
                note = semi(E4 * 2, 7) if paid > 0 else semi(E1 * 2, 0)
                song.hit(song.at(b, 0), bell(note, min(1.0, abs(paid) * 2)))


# --------------------------------------------------------------------------
# 4. Keep or drop: a phase transition
# --------------------------------------------------------------------------


class KeepOrDrop(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("Keep or drop: a rule freezes out of repetition")
        self.play(FadeIn(cap))

        saved, upkeep, floor, b = 1.0, 3.0, 1.0, 1.0
        n = ValueTracker(0.0)
        price = ValueTracker(upkeep)

        def a_val():
            return price.get_value() + floor - n.get_value() * saved

        ax = Axes(
            x_range=[-2.2, 2.2, 1],
            y_range=[-2.5, 6, 1],
            x_length=6,
            y_length=4.2,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(RIGHT * 2.6 + DOWN * 0.5)
        xl = T("how firmly the rule is held (φ)", 17, DIM).next_to(ax.x_axis, DOWN, buff=0.2)
        yl = T("energy  a·φ² + b·φ⁴", 17, RULE).next_to(ax, UP, buff=0.05)

        def V(phi):
            return 0.5 * (a_val() * phi**2 + b * phi**4)

        curve = always_redraw(
            lambda: ax.plot(
                lambda p: np.clip(V(p), -2.5, 6), x_range=[-2.2, 2.2], color=RULE, stroke_width=5
            )
        )

        def phi_min():
            a = a_val()
            return np.sqrt(-a / (2 * b)) if a < 0 else 0.0

        ball = always_redraw(
            lambda: Dot(
                ax.c2p(phi_min(), np.clip(V(phi_min()), -2.5, 6)) + UP * 0.17,
                radius=0.17,
                color=INK,
            )
        )

        # left: the pattern recurring
        left_anchor = LEFT * 4.6 + UP * 1.4
        n_lbl = always_redraw(
            lambda: T(f"seen n = {int(round(n.get_value()))} times", 24).move_to(
                LEFT * 4.0 + UP * 1.9
            )
        )
        crit = (upkeep + floor) / saved
        crit_lbl = always_redraw(
            lambda: T(
                "keep it once n > (upkeep + floor) / saved = "
                f"{(price.get_value() + floor) / saved:.0f}",
                18,
                DIM,
            ).move_to(LEFT * 3.6 + UP * 1.3)
        )
        a_lbl = always_redraw(
            lambda: T(
                f"a = upkeep + floor − n·saved = {a_val():+.1f}",
                20,
                RULE,
            ).move_to(LEFT * 3.6 + DOWN * 2.7)
        )
        status = always_redraw(
            lambda: T(
                "rule kept" if a_val() < 0 else "dropped",
                30,
                LEARNED if a_val() < 0 else FORGOT,
                weight="BOLD",
            ).move_to(LEFT * 3.6 + DOWN * 1.9)
        )
        occurrences = VGroup()

        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(curve), FadeIn(ball))
        self.play(FadeIn(n_lbl), FadeIn(crit_lbl), FadeIn(a_lbl), FadeIn(status))
        self.track("held", lambda: phi_min() / 1.6)
        self.track("a", a_val)
        for k in range(1, 7):
            occ = Square(0.32, color=RULE, fill_opacity=0.8, stroke_width=0)
            occ.move_to(left_anchor + RIGHT * 0.45 * (k - 1) + DOWN * 1.3 + LEFT * 0.3)
            occurrences.add(occ)
            self.event("seen", k=k)
            self.play(FadeIn(occ, scale=1.4), n.animate.set_value(k), run_time=1.1)
            if k == int(crit) + 1:
                self.play(Flash(ball, color=LEARNED, flash_radius=0.4))
        tag = theorem_tag(
            ["pattern_nucleates_iff", "pattern_crystallizes"],
            "known: MDL two-part code + Landau theory; the reading as memory is ours",
        )
        self.play(FadeIn(tag))
        self.wait(1.5)

        cap2 = caption("Raise the upkeep price, the temperature, and it melts")
        self.play(Transform(cap, cap2))
        self.play(price.animate.set_value(7.5), run_time=3.5, rate_func=smooth)
        tag2 = theorem_tag(["pattern_dissolves"], "known: the same inequality, read the other way")
        self.play(Transform(tag, tag2))
        self.wait(1)
        cap3 = caption("Cool it again, and the rule re-forms")
        self.play(Transform(cap, cap3))
        self.play(price.animate.set_value(upkeep), run_time=3, rate_func=smooth)
        self.wait(2)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        held = np.clip(curve("held"), 0, 1)
        a = curve("a")
        # a kept rule is a bass note that locks in; melting lets it go
        mix.tone(D2, 0.45 * held, harmonics=(1, 0.6, 0.4, 0.2))
        mix.tone(D2 * 1.5, 0.2 * held)
        # near the transition (a close to 0) the pattern wavers: a rough voice
        near = np.exp(-(a**2) / 2)
        mix.tone(D4, 0.18 * near, rough=near)
        for at, kind, kw in events:
            if kind == "seen":
                mix.pluck(at, float(semis(D4, [0, 4, 7, 12, 16, 19][kw["k"] - 1])), 0.4)

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: keep or drop. The hook is the pattern. Each time it is seen it
        comes round again; below the critical count it is loose and played
        alone, and once it nucleates the horns and bass lock onto it: the hook
        becomes part of the groove. Heat it up and it falls apart again."""
        held = np.clip(curve("held"), 0, 1)
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            kept = held[i] > 0.15
            song.drums(b, hat_g=0.8)
            if kept:
                song.bassline(b)
                for st in (0, 6):
                    song.stab(song.at(b, st), 0.6 + 0.5 * held[i])
            else:
                song.hit(song.at(b, 0), bass(E1, 0.9))
            song.hook(b, gain=0.9, jitter=0.0 if kept else 0.9, seed=b, rough=0.0 if kept else 0.5)
        for at, kind, _ in events:
            if kind == "seen":
                song.hit(song.q(at), bell(semi(E4 * 2, 0), 0.5))


# --------------------------------------------------------------------------
# 8. The flip
# --------------------------------------------------------------------------


class Flip(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("The flip: boredom that adds up, and resets on learning")
        self.play(FadeIn(cap))

        eps, theta = 0.25, 6
        ax = Axes(
            x_range=[0, 30, 1],
            y_range=[0, 1.2, 0.5],
            x_length=10,
            y_length=2.0,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(UP * 0.9 + RIGHT * 0.6)
        fun_lbl = T("fun each\nmoment", 18, LEARNED).next_to(ax, LEFT, buff=0.15).shift(UP * 0.6)
        eps_line = ax.plot(lambda x: eps, x_range=[0, 30], color=DIM)
        eps_lbl = T("ε", 22, DIM).next_to(eps_line, RIGHT, buff=0.1)

        pax = Axes(
            x_range=[0, 30, 1],
            y_range=[0, theta + 1, 1],
            x_length=10,
            y_length=2.1,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(DOWN * 1.75 + RIGHT * 0.6)
        p_lbl = T("pressure", 18, CREATED).next_to(pax, LEFT, buff=0.15).shift(UP * 0.6)
        th_line = pax.plot(lambda x: theta, x_range=[0, 30], color=FORGOT)
        th_lbl = T("θ", 22, FORGOT).next_to(th_line, RIGHT, buff=0.1)

        self.play(Create(ax), Create(pax), FadeIn(fun_lbl), FadeIn(p_lbl))
        self.play(Create(eps_line), FadeIn(eps_lbl), Create(th_line), FadeIn(th_lbl))

        rng = random.Random(7)
        # phase A: learning in every window of θ moments → pressure stays below θ
        funs = []
        for i in range(14):
            funs.append(rng.uniform(0.45, 1.0) if i % 4 == 0 else rng.uniform(0.02, 0.2))
        # phase B: stale basin
        funs += [rng.uniform(0.0, 0.12) for _ in range(7)]
        pressure = 0
        bars = VGroup()
        pbars = VGroup()
        sub = T("real learning in every window: pressure never reaches θ", 20, DIM).next_to(
            cap, DOWN, buff=0.2
        )
        self.play(FadeIn(sub))
        tag = theorem_tag(
            ["learning_holds_off_flip"], "looks new as a guarantee; boredom and restarts are known"
        )
        self.play(FadeIn(tag))
        flipped_at = None
        p_now = ValueTracker(0)
        key = ValueTracker(0)
        self.track("p", lambda: p_now.get_value() / theta)
        self.track("key", key.get_value)
        for i, fv in enumerate(funs):
            if i == 14:
                sub2 = T("a stale basin: nothing to learn here", 20, DIM).move_to(sub)
                tag2 = theorem_tag(
                    ["stale_basin_triggers_flip"],
                    "looks new as a guarantee; boredom and restarts are known",
                )
                self.play(Transform(sub, sub2), Transform(tag, tag2), run_time=0.6)
            pressure = pressure + 1 if fv <= eps else 0
            p_now.set_value(pressure)
            self.event("fun", v=fv, learned=fv > eps)
            x = i + 0.5
            br = Rectangle(
                width=0.28, height=max(ax.c2p(0, fv)[1] - ax.c2p(0, 0)[1], 0.01), stroke_width=0
            )
            br.set_fill(LEARNED if fv > eps else DIM, 0.9)
            br.move_to(ax.c2p(x, 0), aligned_edge=DOWN)
            ph = max(pax.c2p(0, pressure)[1] - pax.c2p(0, 0)[1], 0.01)
            pb = Rectangle(width=0.28, height=ph, stroke_width=0).set_fill(CREATED, 0.85)
            pb.move_to(pax.c2p(x, 0), aligned_edge=DOWN)
            bars.add(br)
            pbars.add(pb)
            self.play(FadeIn(br, shift=UP * 0.1), FadeIn(pb, shift=UP * 0.1), run_time=0.35)
            if pressure >= theta:
                flipped_at = i
                break

        # FLIP
        flip_word = T("flip", 60, FORGOT, weight="BOLD").move_to(
            pax.c2p(flipped_at + 0.5, theta) + UP * 0.9 + RIGHT * 1.2
        )
        self.event("flip")
        self.play(
            Flash(pbars[-1], color=FORGOT, flash_radius=0.6, num_lines=16),
            FadeIn(flip_word, scale=1.5),
        )
        key.set_value(5)
        self.play(FadeOut(flip_word))
        sub3 = T(
            "move on, reset, or drop structure: the world creates new uncertainty", 20, DIM
        ).move_to(sub)
        self.play(Transform(sub, sub3))
        pressure = 0
        for j in range(flipped_at + 1, 30):
            fv = rng.uniform(0.5, 1.0) * np.exp(-(j - flipped_at - 1) / 6) + 0.05
            pressure = pressure + 1 if fv <= eps else 0
            p_now.set_value(pressure)
            self.event("fun", v=fv, learned=fv > eps)
            x = j + 0.5
            br = Rectangle(
                width=0.28, height=max(ax.c2p(0, fv)[1] - ax.c2p(0, 0)[1], 0.01), stroke_width=0
            )
            br.set_fill(LEARNED if fv > eps else DIM, 0.9)
            br.move_to(ax.c2p(x, 0), aligned_edge=DOWN)
            ph = max(pax.c2p(0, pressure)[1] - pax.c2p(0, 0)[1], 0.01)
            pb = Rectangle(width=0.28, height=ph, stroke_width=0).set_fill(CREATED, 0.85)
            pb.move_to(pax.c2p(x, 0), aligned_edge=DOWN)
            self.play(FadeIn(br, shift=UP * 0.1), FadeIn(pb, shift=UP * 0.1), run_time=0.22)
        self.wait(2)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        p, key = curve("p"), curve("key")
        root = D2 * 2 ** (key / 12)
        mix.tone(root, 0.16, harmonics=(1, 0.5, 0.25))
        # boredom adds up: a tension tone that climbs and trembles with pressure
        trem = 1 + 0.6 * np.sin(2 * np.pi * (3 + 9 * p) * mix.t)
        mix.tone(D4 * 2 ** (p * 0.9), 0.22 * p * trem, rough=p)
        for at, kind, kw in events:
            k = float(np.interp(at, mix.t, key))
            if kind == "fun" and kw["learned"]:
                mix.pluck(at, float(semis(D4 * 2 ** (k / 12), 7 + 5 * kw["v"])), 0.5 * kw["v"])
            elif kind == "fun":
                mix.blip(at, D4 / 2, 0.08)
            elif kind == "flip":
                mix.swell(at, D4, amp=0.6)

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: the flip. Each moment of real learning is a clav chop; a
        moment without learning is a hole in the groove. Pressure is a riser
        under it, and the hats thin as boredom adds up. At the flip, a fill, and
        everyone comes in on the one a fourth higher."""
        p, key = curve("p"), curve("key")
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            k = float(key[i])
            song.drums(b, hat_g=1 - 0.8 * float(p[i]))
            song.bassline(b, 0.85, key=k)
            if p[i] > 0.05:
                song.hit(song.at(b, 0), riser(BAR, float(p[i])))
        for at, kind, kw in events:
            t = song.q(at)
            k = float(np.interp(t, mix.t, key))
            if kind == "fun" and kw["learned"]:
                song.hit(t, clav(semi(E4, k + [7, 10, 12, 14][int(kw["v"] * 3.9)]), 1.0))
            elif kind == "flip":
                bar = int(np.ceil(t / BAR))
                for st in range(8, 16):
                    song.hit(song.at(bar - 1, st), snare(0.3 + 0.08 * (st - 8), seed=st))
                song.the_one(bar, key=5)


# --------------------------------------------------------------------------
# 9. Equilibrium (wordless)
# --------------------------------------------------------------------------


class Equilibrium(Sonic, Scene):
    """No text. Two rhythms, robot and partner, drift into phase under HKB
    coupling (in_phase_holds_iff: in-phase is stable when a + 4b > 0), while
    surprise settles on its floor (equilibrium_learning_runs_out)."""

    def construct(self):
        self.sonic_setup()
        a, b = 1.0, 0.1
        omega = 1.6  # shared base frequency
        dt = 1 / 60

        # simulate phases: robot θ1, partner θ2; relative phase φ = θ1 − θ2
        # dφ/dt = −a sin φ − 2b sin 2φ  (the hkb drift), split evenly
        steps = int(26 / dt)
        th1 = np.zeros(steps)
        th2 = np.zeros(steps)
        th1[0], th2[0] = 0.0, 2.6
        rng = np.random.default_rng(4)
        coupling = np.clip(np.linspace(0.15, 1.0, steps) * 1.4, 0, 1)
        for k in range(1, steps):
            phi = th1[k - 1] - th2[k - 1]
            drift = coupling[k] * (-a * np.sin(phi) - 2 * b * np.sin(2 * phi))
            noise = rng.normal(0, 0.06) * (1 - coupling[k])
            th1[k] = th1[k - 1] + (omega + 0.5 * drift + noise) * dt
            th2[k] = th2[k - 1] + (omega - 0.5 * drift - noise) * dt

        clock = ValueTracker(0)

        def idx():
            return min(int(clock.get_value()), steps - 1)

        R = 1.25
        c1, c2 = LEFT * 2.6 + UP * 0.5, RIGHT * 2.6 + UP * 0.5
        ring1 = Circle(radius=R, color=LEARNED, stroke_width=2, stroke_opacity=0.5).move_to(c1)
        ring2 = Circle(radius=R, color=SURPRISE, stroke_width=2, stroke_opacity=0.5).move_to(c2)

        def bead(center, th, color):
            return Dot(center + R * np.array([np.cos(th), np.sin(th), 0]), radius=0.16, color=color)

        b1 = always_redraw(lambda: bead(c1, th1[idx()], LEARNED))
        b2 = always_redraw(lambda: bead(c2, th2[idx()], SURPRISE))

        def tether():
            p1 = c1 + R * np.array([np.cos(th1[idx()]), np.sin(th1[idx()]), 0])
            p2 = c2 + R * np.array([np.cos(th2[idx()]), np.sin(th2[idx()]), 0])
            phi = np.angle(np.exp(1j * (th1[idx()] - th2[idx()])))
            closeness = 1 - abs(phi) / np.pi
            return Line(
                p1,
                p2,
                color=INK,
                stroke_width=1 + 3 * closeness,
                stroke_opacity=0.15 + 0.6 * closeness**3,
            )

        line = always_redraw(tether)

        # a surprise trace below, settling onto its floor
        ax_origin = DOWN * 2.6
        W = 10.0

        def trace():
            k = idx()
            ts = np.linspace(0, k, 200).astype(int) if k > 1 else np.array([0, 1])
            pts = []
            for j in ts:
                phi = np.angle(np.exp(1j * (th1[j] - th2[j])))
                s = 0.15 + 0.9 * abs(phi) / np.pi + 0.08 * np.sin(j * 0.21) * (1 - coupling[j])
                pts.append(ax_origin + RIGHT * (-W / 2 + W * j / steps) + UP * s)
            from manim import VMobject

            m = VMobject(stroke_color=SURPRISE, stroke_width=3, stroke_opacity=0.8)
            m.set_points_smoothly(pts) if len(pts) > 2 else m.set_points_as_corners(pts)
            return m

        floor_line = Line(
            ax_origin + LEFT * W / 2 + UP * 0.15,
            ax_origin + RIGHT * W / 2 + UP * 0.15,
            color=FLOOR,
            stroke_width=1.5,
            stroke_opacity=0.6,
        )
        tr = always_redraw(trace)

        self.play(
            FadeIn(ring1), FadeIn(ring2), FadeIn(b1), FadeIn(b2), FadeIn(floor_line), run_time=1.5
        )
        self.add(line, tr)
        self.track("th1", lambda: th1[idx()])
        self.track("th2", lambda: th2[idx()])
        self.track("light", lambda: ring1.get_stroke_opacity() / 0.5)
        self.play(clock.animate.set_value(steps - 1), run_time=26, rate_func=linear)
        self.wait(1)
        everything = VGroup(ring1, ring2, b1, b2, line, tr, floor_line)
        for m in (b1, b2, line, tr):
            m.clear_updaters()
        self.play(
            everything.animate.set_opacity(0.0), run_time=4, rate_func=rate_functions.ease_in_sine
        )
        self.wait(1.5)
        # the flip, wordless: from the grounded equilibrium, a new game begins
        seed = Dot(ORIGIN, radius=0.05, color=CREATED).set_opacity(0)
        self.add(seed)
        self.track("seed", seed.get_fill_opacity)
        self.play(seed.animate.set_opacity(1).scale(1.6), run_time=1.5)
        ring = Circle(radius=0.6, color=CREATED, stroke_width=1.5, stroke_opacity=0.35)
        self.play(Create(ring), run_time=1.2)
        orbit = ValueTracker(np.pi / 2)
        seed.add_updater(
            lambda m: m.move_to(
                0.6 * np.array([np.cos(orbit.get_value()), np.sin(orbit.get_value()), 0])
            )
        )
        self.play(
            orbit.animate.increment_value(2 * np.pi),
            run_time=3,
            rate_func=rate_functions.ease_in_quad,
        )
        seed.clear_updaters()
        self.play(FadeOut(seed), FadeOut(ring), run_time=1.5)
        self.wait(1)
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        th1, th2, light, seed = curve("th1"), curve("th2"), curve("light"), curve("seed")
        live = th1 != 0
        light = np.where(live, np.clip(light, 0, 1), 0)
        phi = np.abs(np.angle(np.exp(1j * (th1 - th2))))
        # two voices, robot left and partner right: a tritone apart in anti-phase,
        # unison when they move together
        mix.tone(D4, 0.22 * light, pan=-0.7)
        mix.tone(D4 * 2 ** (phi / np.pi * 6 / 12), 0.22 * light, pan=0.7)
        # and two rhythms from the same phases: they fall into one beat
        ticks_from_phase(mix, 4 * th1, D6 / 2, 0.35 * light, pan=-0.7)
        ticks_from_phase(mix, 4 * th2, D6 / 2 * 1.5, 0.35 * light, pan=0.7)
        mix.tone(D2, 0.14 * light, harmonics=(1, 0.5, 0.25))
        # surprise above its floor, settling
        mix.hiss(0.05 * light * (phi / np.pi))
        # the new game: one soft voice, a fourth up
        mix.tone(D4 * 2 ** (5 / 12), 0.2 * np.clip(seed, 0, 1), harmonics=(1, 0.2))

    @staticmethod
    def funk(mix, curve, events, song):
        """Outro: the dance. The robot (left, clav) and the partner (right, bass)
        play from their own phases, off the grid, and fall into one beat as they
        lock. The drums drop away as the light goes. Then the new game lands
        where funk always lands: everybody on the one."""
        th1, th2, light = curve("th1"), curve("th2"), curve("light")
        live = th1 != 0
        light = np.where(live, np.clip(light, 0, 1), 0)
        # the band underneath fades out with the light
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            if light[i] > 0.05:
                song.drums(b, kick_g=light[i], snare_g=light[i] * 0.7, hat_g=light[i] * 0.6)
        for ph, pan, make in (
            (th1, -0.7, lambda g: clav(semi(E4, 7), g)),
            (th2, 0.7, lambda g: bass(E1 * 2, g)),
        ):
            turns = np.floor(4 * ph / (2 * np.pi))
            for i in np.nonzero(np.diff(turns) != 0)[0]:
                if light[i] > 0.02:
                    song.hit(i / 44100, make(float(light[i])), pan=pan)
        seed = curve("seed")
        on = np.nonzero(seed > 0.05)[0]
        if len(on):
            bar = int(np.ceil(on[0] / 44100 / BAR - 1e-6))
            song.the_one(min(bar, song.bars - 1), gain=1.1)


# --------------------------------------------------------------------------
# Act III: the infinite game
# --------------------------------------------------------------------------


class Imitation(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("The Turing test is a finite game: win by imitation")
        self.play(FadeIn(cap))

        person = np.array([0.30, 0.22, 0.16, 0.14, 0.10, 0.08])
        start = np.array([0.05, 0.08, 0.12, 0.20, 0.25, 0.30])
        k = ValueTracker(0.0)

        def machine():
            m = (1 - k.get_value()) * start + k.get_value() * person
            return m / m.sum()

        base = LEFT * 5.3 + DOWN * 1.6
        bw, gapx, scale = 0.32, 0.95, 9.0

        def bars():
            g = VGroup()
            for i, (p, m) in enumerate(zip(person, machine(), strict=True)):
                x = base + RIGHT * gapx * i
                rp = Rectangle(width=bw, height=p * scale, stroke_width=0).set_fill(SURPRISE, 0.85)
                rp.move_to(x + UP * p * scale / 2)
                rm = Rectangle(width=bw, height=m * scale, stroke_width=0).set_fill(LEARNED, 0.85)
                rm.move_to(x + RIGHT * (bw + 0.04) + UP * m * scale / 2)
                g.add(rp, rm)
            return g

        hist = always_redraw(bars)
        axis = Line(base + LEFT * 0.3, base + RIGHT * (gapx * 6), color=DIM)
        msg_lbl = T("kinds of message", 17, DIM).next_to(axis, DOWN, buff=0.15)
        key = (
            VGroup(
                VGroup(
                    Square(0.2, stroke_width=0, fill_opacity=0.9).set_fill(SURPRISE),
                    T("a person", 18, SURPRISE),
                ).arrange(RIGHT, buff=0.12),
                VGroup(
                    Square(0.2, stroke_width=0, fill_opacity=0.9).set_fill(LEARNED),
                    T("the machine", 18, LEARNED),
                ).arrange(RIGHT, buff=0.12),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            .move_to(base + UP * 3.4 + RIGHT * 1.0)
        )

        def kl():
            m = machine()
            return float(np.sum(m * np.log2(m / person)))

        meter_c = RIGHT * 3.6 + DOWN * 1.6
        meter_t = T("what the judge learns\nper message", 20).move_to(meter_c + UP * 3.3)
        meter_axis = Line(meter_c + LEFT * 0.8, meter_c + RIGHT * 0.8, color=DIM)
        k0 = kl()

        def meter():
            h = kl() / k0 * 2.4 + 0.001
            r = Rectangle(width=0.9, height=h, stroke_width=0).set_fill(CREATED, 0.9)
            return r.move_to(meter_c + UP * h / 2)

        mbar = always_redraw(meter)
        mnum = always_redraw(
            lambda: T(f"{kl():.2f} bits", 22, CREATED).next_to(meter_axis, DOWN, buff=0.2)
        )

        self.play(FadeIn(hist), Create(axis), FadeIn(msg_lbl), FadeIn(key))
        self.play(FadeIn(meter_t), Create(meter_axis), FadeIn(mbar), FadeIn(mnum))
        self.track("kl", lambda: kl() / k0)
        self.play(k.animate.set_value(1.0), run_time=6, rate_func=smooth)
        self.wait(0.5)
        cap2 = caption("Passing teaches the judge nothing")
        tag = theorem_tag(
            ["passing_teaches_the_judge_nothing"],
            "framing: the math is a GAN at equilibrium (Goodfellow et al. 2014)",
        )
        self.play(Transform(cap, cap2), FadeIn(tag))
        sub = T("winning the finite game ends the infinite one", 22, DIM).next_to(
            cap, DOWN, buff=0.25
        )
        self.play(FadeIn(sub))
        self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        kl = np.clip(curve("kl"), 0, 1)
        # a person (left) and the machine (right): the gap between them is a
        # detuning the judge can hear as beating; at 0 bits it is one tone
        mix.tone(D4, 0.28, pan=-0.5)
        mix.tone(D4 * (1 + 0.09 * kl), 0.28, pan=0.5)
        mix.tone(D2, 0.12, harmonics=(1, 0.5))

    @staticmethod
    def funk(mix, curve, events, song):
        """Bridge: call and response. The person's horns call (left); the
        machine's clav answers (right), off by as many semitones as its messages
        are off. As the gap closes the answer becomes an exact copy, and the
        exchange stops going anywhere."""
        kl = np.clip(curve("kl"), 0, 1)
        call = ((0, 7), (3, 10), (6, 12), (10, 10), (12, 7))
        rng = np.random.default_rng(9)
        for b in range(song.bars):
            song.drums(b, snare_g=0.7, hat_g=0.6)
            song.bassline(b, 0.7)
            if b % 2 == 0:
                for st, n in call:
                    song.hit(song.at(b, st), horn([semi(E4, n)], 0.9), pan=-0.6)
            else:
                i = min(int(b * BAR * 44100), mix.n - 1)
                for st, n in call:
                    off = int(round(rng.normal(0, 1) * 4 * kl[i]))
                    song.hit(song.at(b, st), clav(semi(E4, n + off), 1.0), pan=0.6)


class Teacher(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("An infinite learner is an infinite teacher")
        self.play(FadeIn(cap))

        ax = Axes(
            x_range=[0, 20, 1],
            y_range=[0, 12, 1],
            x_length=9.5,
            y_length=4.6,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(DOWN * 0.45 + LEFT * 0.6)
        xl = T("time", 18, DIM).next_to(ax.x_axis, DOWN, buff=0.12).align_to(ax.x_axis, RIGHT)
        yl = T("total learned", 18, INK).next_to(ax.y_axis, UP, buff=0.12)

        stop = 11.0
        uA0 = 1.5

        def cumB(t):  # B keeps learning, then stops
            tt = min(t, stop)
            return 0.75 * tt * (1 - 0.02 * tt)

        def cumA(t):  # A stays under uA0 + cumB and approaches it
            lag = 1.6
            target = uA0 + cumB(max(t - lag, 0))
            ramp = 1 - np.exp(-t / 2.5)
            return min(target * ramp, uA0 + cumB(t) - 0.05)

        t = ValueTracker(0.01)
        B_curve = always_redraw(
            lambda: ax.plot(cumB, x_range=[0, t.get_value()], color=SURPRISE, stroke_width=5)
        )
        bound = always_redraw(
            lambda: ax.plot(
                lambda x: uA0 + cumB(x),
                x_range=[0, t.get_value()],
                color=INK,
                stroke_width=2,
                stroke_opacity=0.5,
            )
        )
        A_curve = always_redraw(
            lambda: ax.plot(cumA, x_range=[0, t.get_value()], color=LEARNED, stroke_width=5)
        )
        labels = (
            VGroup(
                T("B, the teacher", 18, SURPRISE),
                T("A's ceiling: A's start + all B learned", 18, DIM),
                T("A, the learner", 18, LEARNED),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            .to_corner(UP + RIGHT, buff=0.4)
            .shift(DOWN * 0.9)
        )

        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(labels))
        self.add(bound, B_curve, A_curve)
        self.track("A", lambda: cumA(t.get_value()) / 12)
        self.track("B", lambda: cumB(t.get_value()) / 12)
        tag = theorem_tag(
            ["learner_keeps_pace_with_teacher"], "framing: self-play and open-endedness are known"
        )
        self.play(t.animate.set_value(stop), FadeIn(tag), run_time=5, rate_func=linear)
        cap2 = caption("A teacher who stops learning caps the learner")
        tag2 = theorem_tag(
            ["finite_teacher_finite_learner"], "framing: self-play and open-endedness are known"
        )
        self.play(Transform(cap, cap2), Transform(tag, tag2))
        self.play(t.animate.set_value(20), run_time=4, rate_func=linear)
        cap3 = caption("Both ways round: each is the other's teacher")
        self.play(Transform(cap, cap3))
        self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        A, B = curve("A"), curve("B")
        # the teacher on the right, the learner on the left: each pluck is learning,
        # and the learner's plucks stop soon after the teacher's do
        plucks_from_rises(mix, B, root=D4 * 1.5, pan=0.7, step=0.3)
        plucks_from_rises(mix, A, root=D4, pan=-0.7, step=0.3)
        mix.tone(D2, 0.12 + 0.2 * np.clip(A, 0, 1), harmonics=(1, 0.5, 0.25))

    @staticmethod
    def funk(mix, curve, events, song):
        """Bridge: the teacher (right) climbs the scale while it learns; the
        learner (left) follows a bar behind and can only go as far as the
        teacher has. When the teacher stops, both riffs freeze."""
        A, B = curve("A"), curve("B")
        scale = [0, 2, 3, 5, 7, 9, 10, 12, 14, 15, 17, 19]
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            song.drums(b, hat_g=0.7)
            song.bassline(b, 0.7)
            top_b = int(np.clip(B[i], 0, 1) * 11)
            top_a = int(np.clip(A[i], 0, 1) * 11)
            for k, st in enumerate((0, 3, 6, 10)):
                song.hit(song.at(b, st), clav(semi(E4, scale[max(top_b - 3 + k, 0)]), 0.9), 0.6)
                nb = scale[max(top_a - 3 + k, 0)]
                song.hit(song.at(b, st + 8), clav(semi(E4, nb), 0.9), pan=-0.6)


class TwoEquilibria(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("Two ways a conversation settles")
        self.play(FadeIn(cap))
        divider = Line(UP * 2.6, DOWN * 2.9, color=DIM, stroke_opacity=0.4)
        left_t = T("stuck", 26, FORGOT, weight="BOLD").move_to(LEFT * 3.5 + UP * 2.5)
        right_t = T("grounded", 26, LEARNED, weight="BOLD").move_to(RIGHT * 3.5 + UP * 2.5)
        self.play(Create(divider), FadeIn(left_t), FadeIn(right_t))

        from manim import RoundedRectangle

        def bubble(n_words, center, color, side):
            if n_words <= 0:
                d = Dot(center, radius=0.05, color=color)
                return d
            w = 0.22 * n_words + 0.3
            box = RoundedRectangle(
                corner_radius=0.15, width=w, height=0.42, color=color, stroke_width=2
            )
            words = VGroup(
                *[
                    Line(LEFT * 0.08, RIGHT * 0.08, color=color, stroke_width=4)
                    for _ in range(n_words)
                ]
            ).arrange(RIGHT, buff=0.06)
            g = VGroup(box, words)
            g.move_to(center)
            if side == "L":
                g.align_to(center + LEFT * 2.4, LEFT)
            else:
                g.align_to(center + RIGHT * 2.4, RIGHT)
            return g

        words_L = ValueTracker(0)
        words_R = ValueTracker(0)
        cnt_L = always_redraw(
            lambda: T(f"words so far: {int(words_L.get_value())}", 20, FORGOT).move_to(
                LEFT * 3.5 + DOWN * 2.55
            )
        )
        cnt_R = always_redraw(
            lambda: T(f"words so far: {int(words_R.get_value())}", 20, LEARNED).move_to(
                RIGHT * 3.5 + DOWN * 2.55
            )
        )
        self.play(FadeIn(cnt_L), FadeIn(cnt_R))

        # grounded: descriptions shrink each round (Clark and Wilkes-Gibbs, 1986)
        grounded = [9, 6, 4, 2, 1, 0, 0]
        stuck = [8] * 7
        shown_L, shown_R = VGroup(), VGroup()
        for i in range(7):
            y = UP * (1.9 - i * 0.5)
            side = "L" if i % 2 == 0 else "R"
            bl = bubble(stuck[i], LEFT * 3.5 + y, FORGOT if side == "L" else INK, side)
            br = bubble(grounded[i], RIGHT * 3.5 + y, LEARNED if side == "L" else INK, side)
            shown_L.add(bl)
            shown_R.add(br)
            for w in range(stuck[i]):
                self.event("word", after=0.05 + w * 0.07, pan=-0.75, high=side == "L")
            for w in range(grounded[i]):
                self.event("word", after=0.05 + w * 0.07, pan=0.75, high=side == "L")
            self.play(
                FadeIn(bl, shift=UP * 0.1),
                FadeIn(br, shift=UP * 0.1),
                words_L.animate.increment_value(stuck[i]),
                words_R.animate.increment_value(grounded[i]),
                run_time=0.7,
            )
        tag = theorem_tag(
            ["stuck_equilibrium_costs_words_forever", "grounded_equilibrium_needs_no_words"],
            "framing: shrinking references are Clark and Wilkes-Gibbs (1986)",
        )
        self.play(FadeIn(tag))
        note_L = T("surprise never learned away:\nwords grow without bound", 18, FORGOT).next_to(
            cnt_L, UP, buff=0.15
        )
        note_R = T("every message already predicted:\nno words needed", 18, LEARNED).next_to(
            cnt_R, UP, buff=0.15
        )
        for w in range(60):  # the stuck side keeps talking
            self.event("word", after=w * 2.5 / 60, pan=-0.75, high=w % 2 == 0)
        self.play(
            FadeIn(note_L), FadeIn(note_R), words_L.animate.increment_value(400), run_time=2.5
        )
        self.wait(1.5)

        cap2 = caption("Neither pays any fun, so the flip fires in both")
        self.play(Transform(cap, cap2))
        esc = T("an escape", 30, FORGOT, weight="BOLD").move_to(LEFT * 3.5 + UP * 0.2)
        new = T("a new game", 30, LEARNED, weight="BOLD").move_to(RIGHT * 3.5 + UP * 0.2)
        self.play(
            shown_L.animate.set_opacity(0.12),
            shown_R.animate.set_opacity(0.12),
            FadeOut(note_L),
            FadeOut(note_R),
        )
        self.event("flip", pan=-0.6)
        self.play(
            Flash(esc.get_center(), color=FORGOT, flash_radius=1.2, num_lines=14),
            FadeIn(esc, scale=1.3),
        )
        self.event("flip", pan=0.6)
        self.play(
            Flash(new.get_center(), color=LEARNED, flash_radius=1.2, num_lines=14),
            FadeIn(new, scale=1.3),
        )
        tag2 = theorem_tag(
            ["stale_basin_triggers_flip"], "the flip is what keeps the game infinite"
        )
        self.play(Transform(tag, tag2))
        self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.1, harmonics=(1, 0.5))
        for at, kind, kw in events:
            if kind == "word":
                mix.blip(at, D6 if kw["high"] else D6 * 0.75, 0.3, pan=kw["pan"])
            elif kind == "flip":
                mix.swell(at, D4, amp=0.5, pan=kw["pan"])

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: two equilibria. Every word is a percussive chop, stuck on the
        left and grounded on the right. The stuck side never lets up; the
        grounded side thins until only the one is left. Then a flip in each."""
        for b in range(song.bars):
            song.drums(b)
            song.bassline(b, 0.8)
        for at, kind, kw in events:
            t = song.q(at)
            if kind == "word":
                n = 10 if kw["high"] else 7
                song.hit(t, clav(semi(E4, n), 0.7), pan=kw["pan"])
            elif kind == "flip":
                bar = int(np.ceil(t / BAR))
                song.stab(song.at(bar, 0), 1.0, pan=kw["pan"])
                song.hit(song.at(bar, 0), kick(1.0))


# --------------------------------------------------------------------------
# Asimov's Runaround: weighted laws stall
# --------------------------------------------------------------------------


class Runaround(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("Runaround: two weighted laws pull against each other")
        self.play(FadeIn(cap))

        # top view: the selenium pool and Speedy
        c = LEFT * 3.2 + DOWN * 0.4
        pool = Circle(radius=0.45, color=CREATED, fill_opacity=0.5, stroke_width=0).move_to(c)
        pool_lbl = T("selenium", 16, CREATED).next_to(pool, DOWN, buff=0.1)
        r_star = 1.6
        circle = Circle(radius=r_star, color=DIM, stroke_width=1.5, stroke_opacity=0.5).move_to(c)

        # the net pull: the order draws Speedy in, the danger pushes him out
        ax = Axes(
            x_range=[0, 3.2, 1],
            y_range=[-1.5, 1.5, 1],
            x_length=5.2,
            y_length=3.4,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).shift(RIGHT * 2.9 + DOWN * 0.4)

        def pull(r):  # positive: toward the pool
            return np.tanh(1.6 * (r - r_star))

        pull_curve = ax.plot(pull, x_range=[0.05, 3.2], color=RULE, stroke_width=4)
        xl = T("distance from the pool →", 16, DIM).next_to(ax, DOWN, buff=0.15)
        far_lbl = T("order (Second Law) wins: go in", 15, LEARNED).move_to(ax.c2p(2.3, 1.25))
        near_lbl = T("danger (Third Law) wins: back off", 15, FORGOT).move_to(ax.c2p(1.0, -1.25))
        zero = Dot(ax.c2p(r_star, 0), radius=0.09, color=INK)

        r = ValueTracker(3.0)
        ang = ValueTracker(0.0)
        speedy = always_redraw(
            lambda: Dot(
                c + r.get_value() * np.array([np.cos(ang.get_value()), np.sin(ang.get_value()), 0]),
                radius=0.13,
                color=LEARNED,
            )
        )
        self.track("r", lambda: r.get_value())
        self.track("ang", lambda: ang.get_value())

        self.play(FadeIn(pool), FadeIn(pool_lbl), Create(ax), FadeIn(xl), FadeIn(speedy))
        self.play(Create(pull_curve), FadeIn(far_lbl), FadeIn(near_lbl))
        self.play(r.animate.set_value(r_star), ang.animate.set_value(1.2), run_time=2.5)
        self.play(FadeIn(zero), Create(circle))
        tag = theorem_tag(
            ["weighted_laws_can_stall"],
            "known: the intermediate value theorem; the reading of Asimov (1942) is ours",
        )
        sub = T("the pulls cancel, so he circles: a stuck equilibrium", 20, DIM).next_to(
            cap, DOWN, buff=0.2
        )
        self.play(FadeIn(sub), FadeIn(tag))
        self.play(ang.animate.increment_value(4 * np.pi), run_time=6, rate_func=linear)

        cap2 = caption("Powell steps into danger: a flip from outside")
        sub2 = T("our flip does the same from inside: no fun at the circle", 20, DIM).move_to(sub)
        self.event("flip")
        self.play(Transform(cap, cap2), Transform(sub, sub2), Flash(speedy, color=FORGOT))
        self.play(
            r.animate.set_value(3.6),
            ang.animate.increment_value(0.8),
            run_time=2,
            rate_func=rate_functions.ease_in_quad,
        )
        tag2 = theorem_tag(
            ["weighted_laws_can_stall", "stale_basin_triggers_flip"],
            "Asimov's laws prescribe; the laws of learning describe",
        )
        self.play(Transform(tag, tag2))
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        r, ang = curve("r"), curve("ang")
        # the same four notes each time round the pool: a loop that never resolves
        motif = np.array([0, 3, 6, 3])  # a diminished figure, no home note
        step = np.floor(ang / (np.pi / 2)).astype(int)
        f = semis(D4, motif[step % 4])
        mix.tone(f, 0.25 * (r < 3.0), harmonics=(1, 0.3), rough=np.full(mix.n, 0.25))
        # the two pulls as two drones: they meet at the circle
        mix.tone(D2, 0.14, pan=-0.5)
        mix.tone(D2 * 2 ** (6 / 12), 0.14, pan=0.5)
        for at, kind, _ in events:
            if kind == "flip":
                mix.swell(at, D4, amp=0.6)

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: Runaround. While Speedy circles, the band plays one bar of a
        diminished figure, exactly the same every time, with no home note: a
        loop that never resolves. Powell's flip is a fill and the one."""
        r = curve("r")
        flip_bar = song.bars
        for at, kind, _ in events:
            if kind == "flip":
                flip_bar = int(np.ceil(song.q(at) / BAR))
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            if b < flip_bar and r[i] < 3.0:
                for st, n in ((0, 0), (4, 3), (8, 6), (12, 3)):
                    song.hit(song.at(b, st), clav(semi(E4, n), 0.9, rough=0.3))
                    song.hit(song.at(b, st), kick(0.8))
                    song.hit(song.at(b, st + 2), hat(0.5))
            elif b < flip_bar:
                song.drums(b, ghost_g=0)
            else:
                song.drums(b)
                song.bassline(b, key=5)
        if flip_bar < song.bars:
            for st in range(8, 16):
                song.hit(song.at(flip_bar - 1, st), snare(0.35 + 0.08 * (st - 8), seed=st))
            song.the_one(flip_bar, key=5)


# --------------------------------------------------------------------------
# A shared global workspace: taking the blocks
# --------------------------------------------------------------------------


class Workspace(Sonic, Scene):
    def construct(self):
        self.sonic_setup()
        cap = caption("A shared workspace: specialists bid, the winner is broadcast")
        self.play(FadeIn(cap))

        # specialists bid with precision-weighted surprise
        names = ["image JEPA", "clip JEPA", "audio", "speech + vision", "consult"]
        bids = [0.35, 0.55, 0.25, 0.9, 0.4]
        bars = VGroup()
        labels = VGroup()
        for i, (n, b) in enumerate(zip(names, bids, strict=True)):
            x = LEFT * 4.6 + RIGHT * i * 1.15 + DOWN * 1.2
            bar = Rectangle(width=0.6, height=b * 2.6, stroke_width=0).set_fill(SURPRISE, 0.8)
            bar.move_to(x, aligned_edge=DOWN)
            bars.add(bar)
            labels.add(T(n, 13, DIM).next_to(x, DOWN, buff=0.15))
        self.play(FadeIn(labels))
        for i, bar in enumerate(bars):
            self.event("bid", i=i, b=bids[i])
            self.play(FadeIn(bar, shift=UP * 0.2), run_time=0.45)
        w = int(np.argmax(bids))
        table = Rectangle(width=3.2, height=1.4, color=INK, stroke_width=2).move_to(
            RIGHT * 3.6 + UP * 0.6
        )
        table_lbl = T("the shared table", 16, DIM).next_to(table, UP, buff=0.1)
        self.play(Create(table), FadeIn(table_lbl), bars[w].animate.set_fill(LEARNED, 1))
        chip = bars[w].copy()
        self.event("broadcast")
        self.play(chip.animate.scale(0.5).move_to(table.get_center()), run_time=1)
        rays = VGroup(
            *[
                Line(table.get_center(), bar.get_top(), color=LEARNED, stroke_opacity=0.5)
                for bar in bars
            ]
        )
        self.play(Create(rays), run_time=0.8)
        tag = theorem_tag(
            ["workspace_has_a_winner", "broadcasting_never_hurts"],
            "known: Baars (1988), Goyal et al. (2022); a table shared by two partners is ours",
        )
        self.play(FadeIn(tag))
        self.wait(1.5)
        self.play(*[FadeOut(m) for m in (bars, labels, rays, chip)])

        # taking the blocks
        cap2 = caption("Taking the blocks: it pays only if you learn more from them")
        tag2 = theorem_tag(
            ["taking_the_blocks", "taking_from_a_faster_learner_never_pays"],
            "framing: the math is one line of algebra",
        )
        self.play(
            Transform(cap, cap2),
            Transform(tag, tag2),
            table.animate.move_to(UP * 0.2).stretch(2.2, 0),
        )
        self.play(FadeOut(table_lbl))
        me = T("me: learns 0.5 a block", 18, LEARNED).move_to(LEFT * 4.2 + DOWN * 1.6)
        them = T("my partner: learns 1.0 a block", 18, SURPRISE).move_to(RIGHT * 4.0 + DOWN * 1.6)
        self.play(FadeIn(me), FadeIn(them))
        cap_n = 8
        mine = ValueTracker(4)
        r_me, r_them = 0.5, 1.0

        def blocks():
            g = VGroup()
            for i in range(cap_n):
                col = LEARNED if i < round(mine.get_value()) else SURPRISE
                sq = Square(0.55, stroke_width=0).set_fill(col, 0.85)
                sq.move_to(table.get_left() + RIGHT * (0.55 + 0.82 * i))
                g.add(sq)
            return g

        blk = always_redraw(blocks)
        rate = always_redraw(
            lambda: T(
                "the pair learns "
                f"{r_me * mine.get_value() + r_them * (cap_n - mine.get_value()):.1f} a moment",
                24,
                CREATED,
            ).move_to(DOWN * 2.5)
        )
        self.track("mine", lambda: mine.get_value() / cap_n)
        self.play(FadeIn(blk), FadeIn(rate))
        self.wait(2)
        for _ in range(3):
            self.play(mine.animate.increment_value(1), run_time=1.2)
            self.wait(0.5)
        sub = T("change = blocks taken × (my rate − their rate)", 20, DIM).next_to(
            cap, DOWN, buff=0.2
        )
        self.play(FadeIn(sub))
        self.play(mine.animate.set_value(4), run_time=2)
        self.wait(2)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        mine = curve("mine")
        # blocks learning: plucks at each partner's rate, in each partner's ear
        for k, at in enumerate(np.arange(0, mix.n / SR, 0.25)):
            m = float(np.interp(at, mix.t, mine))
            if m <= 0:
                continue
            if k % 4 == 0:  # me: 0.5 a block, half as often
                mix.pluck(at, D4, 0.5 * m, pan=-0.7, dur=0.6)
            if k % 2 == 0:  # my partner: 1.0 a block
                mix.pluck(at + 0.12, D4 * 1.5, 0.5 * (1 - m), pan=0.7, dur=0.6)
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        for at, kind, kw in events:
            if kind == "bid":
                mix.pluck(at, float(semis(D4, 12 * kw["b"])), 0.25 + 0.4 * kw["b"])
            elif kind == "broadcast":
                for s, pan in ((0, -0.8), (4, 0.8), (7, -0.3), (12, 0.3)):
                    mix.pluck(at + 0.05, float(semis(D4, s)), 0.35, pan=pan, dur=2.0)

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: the workspace. Each specialist bids with its own instrument.
        The winner is broadcast: for a bar, the whole band plays its rhythm in
        unison. Then the table: my clav (left) plays my slots and repeats itself;
        my partner's horns (right) play theirs and keep moving, because they
        learn faster. Taking their slots leaves the band with less to say."""
        mine = curve("mine")
        broadcast_bar = None
        for at, kind, kw in events:
            t = song.q(at)
            if kind == "bid":
                inst = [kick(1.0), snare(0.9), bass(E1 * 2, 1.0), clav(semi(E4, 7), 1.0)]
                inst.append(horn([semi(E3, c) for c in (0, 7, 10)], 1.0))
                song.hit(t, inst[kw["i"]] * (0.4 + kw["b"]))
            elif kind == "broadcast":
                broadcast_bar = int(np.ceil(t / BAR))
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            song.drums(b, hat_g=0.6, snare_g=0.8)
            if broadcast_bar is not None and b == broadcast_bar:
                for st in (0, 3, 6, 10, 12):
                    song.stab(song.at(b, st), 1.0)
                    song.hit(song.at(b, st), bass(E1, 1.0))
                    song.hit(song.at(b, st), kick(0.8))
                continue
            m = mine[i]
            if m <= 0:
                continue
            song.bassline(b, 0.7)
            slots = int(round(m * 8))
            for sl in range(8):
                if sl < slots:
                    song.hit(song.at(b, 2 * sl), clav(semi(E4, 7), 0.7), pan=-0.6)
                else:
                    n = [0, 3, 5, 7, 10, 12, 14, 15][(sl + b) % 8]
                    song.hit(song.at(b, 2 * sl), horn([semi(E4, n)], 0.6), pan=0.6)
