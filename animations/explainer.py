"""How to stay at the party: animations for the simple explainer of the AUTOMAT theory.

The explainer (draft 3 of docs/theory.md, split into an explainer and an
academic paper) tells the theory as a pool party. These scenes follow it. They
reuse the palette, text helpers and sound vocabulary of laws.py, and add one
rule: every claim on screen carries a badge saying how sure we are, with the
explainer's labels.

    PROVED        checked by Lean: true about the model
    MEASURED      seen in a real experiment, usually small
    SIMULATED     the model run as a program
    INTERPRETED   proved pieces strung together; no single theorem says it
    METAPHOR      a picture that helps, never evidence

    manim -qh explainer.py PoolParty

See EXPLAINER_STORYBOARD.md for the scene list.
"""

import random

import numpy as np
from laws import (
    CREATED,
    DIM,
    FLOOR,
    FORGOT,
    INK,
    LEARNED,
    MONO,
    RULE,
    SURPRISE,
    T,
    caption,
)
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Circle,
    Create,
    CubicBezier,
    Dot,
    FadeIn,
    FadeOut,
    Flash,
    Line,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    VMobject,
    always_redraw,
    linear,
    rate_functions,
    smooth,
)
from sonify import D2, D4, D6, Sonic, plucks_from_rises, semis, surprise_voice

WATER = "#2f81f7"
DEEP = "#1a4fa0"
WOOD = "#3a2a1c"
WOOD_INK = "#f0c9a0"
WALL = "#30363d"
A_COL = "#58a6ff"  # one value of a sense (imitation game)
B_COL = "#db61a2"  # the other value

KINDS = {
    "proved": ("PROVED", LEARNED),
    "measured": ("MEASURED", CREATED),
    "simulated": ("SIMULATED", "#79c0ff"),
    "interpreted": ("INTERPRETED", "#ff7b72"),
    "metaphor": ("METAPHOR", RULE),
}


def badge(kind):
    word, col = KINDS[kind]
    label = Text(word, font="Inter", font_size=15, color=col, weight="BOLD")
    pill = RoundedRectangle(
        corner_radius=0.14, width=label.width + 0.32, height=0.34, stroke_color=col, stroke_width=2
    ).set_fill(col, 0.14)
    label.move_to(pill)
    return VGroup(pill, label)


def claim(kind, text, mono=False):
    words = T(text, 18 if mono else 19, INK if mono else "#c9d1d9", font=MONO if mono else "Inter")
    return VGroup(badge(kind), words).arrange(RIGHT, buff=0.22)


def fit(m, width=13.0):
    if m.width > width:
        m.scale_to_fit_width(width)
    return m


def pool(width, height, center=ORIGIN, deep=False):
    r = RoundedRectangle(corner_radius=0.35, width=width, height=height)
    r.set_fill(DEEP if deep else WATER, 0.28).set_stroke(A_COL, 3)
    return r.move_to(center)


def guest(color=INK, r=0.11):
    return Dot(radius=r, color=color)


class Explainer(Sonic, Scene):
    """Captions on top, the evidence strip at the bottom, a running clock."""

    def setup(self):
        self.sonic_setup()
        self._cap = None
        self._ev = None
        self.clock = ValueTracker(0.0)
        self.add_updater(lambda dt: self.clock.increment_value(dt))
        self.rng = np.random.default_rng(7)

    def cap(self, s, size=30, rt=0.6):
        new = fit(caption(s, size)).set_z_index(10)
        if self._cap is None:
            self.play(FadeIn(new), run_time=rt)
        else:
            self.play(FadeOut(self._cap), FadeIn(new), run_time=rt)
        self._cap = new

    def say(self, *claims, rt=0.5):
        """Replace the evidence strip. Each claim is (kind, text) or (kind, text, mono)."""
        rows = VGroup(*[claim(*c) for c in claims]).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        fit(rows).to_edge(DOWN, buff=0.28).set_z_index(10)
        if self._ev is None:
            self.play(FadeIn(rows), run_time=rt)
        else:
            self.play(FadeOut(self._ev), FadeIn(rows), run_time=rt)
        self._ev = rows

    def wobble(self, dot, home, amp=0.06, speed=None):
        """Keep a guest milling about its home; animate dot.home to move it."""
        dot.home = np.array(home, float)
        ph = self.rng.uniform(0, 6.28)
        w = speed or self.rng.uniform(0.8, 1.6)

        def upd(m):
            t = self.clock.get_value()
            m.move_to(m.home + amp * np.array([np.sin(w * t + ph), np.cos(1.3 * w * t + ph), 0]))

        dot.add_updater(upd)
        return dot

    def move_home(self, dot, to, **kw):
        a = dot.home.copy()
        b = np.array(to, float)
        p = ValueTracker(0.0)

        def upd(m):
            m.home = a + (b - a) * p.get_value()

        dot.add_updater(upd)
        return p.animate(**kw).set_value(1.0), (dot, upd)

    def splash(self, at, color=SURPRISE, size=1.1):
        ring = Circle(radius=0.08, color=color, stroke_width=4).move_to(at)
        self.add(ring)
        return (
            ring.animate(rate_func=rate_functions.ease_out_sine)
            .scale(size / 0.08)
            .set_stroke(opacity=0)
        )

    def end(self):
        for m in self.mobjects:
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.12, harmonics=(1, 0.5))


def meter(label, color, center, height=2.6, width=0.55, value=None, maxv=1.0, size=18):
    """A vertical bar driven by a ValueTracker, with a frame and a label underneath."""
    frame = Rectangle(width=width, height=height, stroke_color=DIM, stroke_width=1.5).move_to(
        center
    )
    lab = T(label, size, color).next_to(frame, DOWN, buff=0.15)

    def bar():
        v = np.clip(value.get_value() / maxv, 0, 1)
        h = max(v * height, 0.001)
        r = Rectangle(width=width - 0.06, height=h, stroke_width=0).set_fill(color, 0.8)
        return r.align_to(frame, DOWN).shift(UP * 0.0).set_x(frame.get_x())

    return VGroup(frame, lab), always_redraw(bar)


# --------------------------------------------------------------------------
# 0. The pool party
# --------------------------------------------------------------------------


class PoolParty(Explainer):
    def construct(self):
        title = T("How to stay at the party", 54, weight="BOLD")
        sub = T("the AUTOMAT theory, the simple version", 26, DIM)
        VGroup(title, sub).arrange(DOWN, buff=0.3)
        self.play(FadeIn(title, shift=UP * 0.2), run_time=1.0)
        self.play(FadeIn(sub), run_time=0.6)
        self.wait(1.0)
        self.play(FadeOut(title), FadeOut(sub))

        p = pool(7.2, 3.2, LEFT * 1.4 + DOWN * 0.5)
        gate_x = p.get_left()[0] - 1.1
        fence = VGroup(
            Line([gate_x, 1.6, 0], [gate_x, 0.15, 0], color=DIM),
            Line([gate_x, -0.85, 0], [gate_x, -2.4, 0], color=DIM),
        )
        gate_lbl = T("gate", 16, DIM).next_to(fence[0], DOWN, buff=0.15)
        house = Rectangle(width=2.0, height=1.5, stroke_color=WALL, stroke_width=3).move_to(
            RIGHT * 4.6 + UP * 1.0
        )
        house.set_fill(WALL, 0.25)
        house_lbl = T("quiet bedroom", 16, DIM).next_to(house, UP, buff=0.12)
        hinge = house.get_corner(DOWN + LEFT) + UP * 0.05
        door = Line(hinge, hinge + UP * 0.7, color=INK, stroke_width=4)

        s = ValueTracker(0.15)
        frame_lbl, bar = meter(
            "my surprise", SURPRISE, RIGHT * 4.6 + DOWN * 1.6, height=1.6, value=s, size=16
        )

        self.cap("The world is a pool party.")
        self.say(("metaphor", "the party is a picture that helps, never evidence"))
        homes = [
            p.get_center() + np.array([x, y, 0])
            for x, y in self.rng.uniform(-1, 1, (11, 2)) * [3.0, 1.2]
        ]
        guests = VGroup(*[self.wobble(guest(), h) for h in homes])
        me = self.wobble(guest(LEARNED, 0.15), p.get_center() + RIGHT * 2.2 + UP * 0.2)
        ring = always_redraw(lambda: Circle(radius=0.25, color=LEARNED, stroke_width=2).move_to(me))
        me_lbl = always_redraw(lambda: T("a learner", 16, LEARNED).next_to(me, DOWN, buff=0.28))
        self.play(Create(p), Create(fence), FadeIn(gate_lbl), FadeIn(guests), run_time=1.2)
        self.play(FadeIn(me), FadeIn(ring), FadeIn(me_lbl), FadeIn(frame_lbl), FadeIn(bar))
        self.track("s", s.get_value)
        fun = ValueTracker(0)
        funl = always_redraw(
            lambda: T(f"fun: {int(fun.get_value())}", 18, LEARNED, font=MONO).move_to(
                RIGHT * 4.6 + DOWN * 0.35
            )
        )

        # someone always arriving
        arrivals = []
        for i in range(3):
            g = self.wobble(guest(CREATED), [gate_x - 0.6, -0.35, 0])
            self.add(g)
            arrivals.append(g)
            anim, _ = self.move_home(
                g, p.get_center() + np.array([-2.6 + 0.8 * i, 1.0 - 0.9 * i, 0])
            )
            self.play(anim, run_time=0.9)
        self.cap("Someone is always arriving. Someone always cannonballs in.")
        self.play(FadeIn(funl), run_time=0.3)
        for at in (
            p.get_center() + RIGHT * 1.5 + UP * 0.6,
            p.get_center() + LEFT * 0.6 + DOWN * 0.6,
            p.get_center() + RIGHT * 2.6 + DOWN * 0.3,
        ):
            self.event("splash")
            self.play(self.splash(at), s.animate.set_value(0.95), run_time=0.5)
            self.event("click")
            self.play(
                Flash(me, color=LEARNED, line_length=0.25),
                s.animate.set_value(0.2),
                fun.animate.increment_value(1),
                run_time=1.1,
            )
        self.cap("Fun is the moment it makes sense.")
        self.wait(1.5)

        self.cap("What runs out is a guest who goes inside and shuts the door.")
        self.play(FadeIn(house), FadeIn(house_lbl), FadeIn(door))
        leaver = guests[3]
        anim, _ = self.move_home(leaver, house.get_center())
        self.play(anim, leaver.animate.set_color(DIM), run_time=2.0)
        self.play(door.animate.rotate(-np.pi / 2, about_point=hinge), run_time=0.6)
        self.event("door")
        self.cap(
            "The theory: how to stay at the party, and tell it from someone just shouting.", 27
        )
        self.wait(2.5)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.hiss(0.05)
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        surprise_voice(mix, curve("s"), amp=0.22)
        for t, kind, _ in events:
            if kind == "splash":
                mix.blip(t, D6, 0.4)
            elif kind == "click":
                mix.pluck(t, float(semis(D4, 12)), 0.6)
            elif kind == "door":
                mix.pluck(t, D2 * 2, 0.5, dur=0.4)


# --------------------------------------------------------------------------
# 1. One tree
# --------------------------------------------------------------------------


class OneTree(Explainer):
    def construct(self):
        ground = Rectangle(width=14.4, height=1.15, stroke_width=0).set_fill(WOOD, 1)
        ground.move_to(DOWN * 2.42)
        g1 = T("The ground: the world's law", 22, WOOD_INK, weight="BOLD")
        g2 = T(
            "an account that can't be overdrawn:\nyou can't learn more than the world gives",
            16,
            "#d9b48c",
        )
        gtxt = VGroup(g1, g2).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        gtxt.move_to(ground).to_edge(LEFT, buff=0.4)

        self.cap("One tree. First, the ground: you can't learn more than the world gives.", 28)
        self.play(FadeIn(ground), FadeIn(gtxt))
        self.say(("proved", "uncertainty_ledger  ·  learning_is_fed_by_the_world", True))
        self.wait(1.2)

        # plant the seed
        top = ground.get_top()[1]
        seed = Dot([0.0, 2.6, 0], radius=0.1, color=LEARNED)
        self.cap("Plant one root in it: keep what pays.")
        self.play(FadeIn(seed))
        self.play(
            seed.animate.move_to([0.0, top - 0.15, 0]),
            run_time=0.8,
            rate_func=rate_functions.ease_in_quad,
        )
        self.event("plant")
        roots = VGroup(
            *[
                CubicBezier(
                    [0.0, top - 0.15, 0],
                    [dx * 0.3, top - 0.4, 0],
                    [dx * 0.8, top - 0.6, 0],
                    [dx, top - 0.95, 0],
                    color=LEARNED,
                    stroke_width=3,
                )
                for dx in (-1.2, -0.5, 0.4, 1.1)
            ]
        )
        trunk = Line([0.0, top - 0.15, 0], [0.0, 0.45, 0], color=LEARNED, stroke_width=10)
        root_box = RoundedRectangle(
            corner_radius=0.12, width=5.4, height=0.86, stroke_color=LEARNED
        )
        root_box.set_fill("#0e1116", 1).move_to([0.0, -1.0, 0])
        r1 = T("Root: keep what pays", 21, LEARNED, weight="BOLD")
        r2 = T("keep it only while it's worth more than it costs", 15, "#b9c6c8")
        rtxt = VGroup(r1, r2).arrange(DOWN, buff=0.06).move_to(root_box)
        self.play(Create(roots), FadeOut(seed), run_time=0.8)
        self.play(Create(trunk), run_time=0.9)
        self.play(FadeIn(root_box), FadeIn(rtxt))
        self.say(("proved", "keep_what_pays_is_best  ·  keep_or_drop_minimizes_code_length", True))
        self.wait(1.2)
        self.cap("The root can't make its own ground. It has to be planted in the world.")
        self.say(("proved", "ledger_needs_a_world_law", True))
        self.wait(1.5)

        # two branches
        j = np.array([0.0, 0.45, 0])
        left_c, right_c = np.array([-3.6, 1.2, 0]), np.array([3.6, 1.2, 0])
        bl = CubicBezier(
            j,
            j + [-0.4, 0.6, 0],
            left_c + [1.2, -0.4, 0],
            left_c + [0.6, -0.35, 0],
            color=LEARNED,
            stroke_width=7,
        )
        br = CubicBezier(
            j,
            j + [0.4, 0.6, 0],
            right_c + [-1.2, -0.4, 0],
            right_c + [-0.6, -0.35, 0],
            color=LEARNED,
            stroke_width=7,
        )

        def box(c, head, body):
            b = RoundedRectangle(
                corner_radius=0.12, width=3.6, height=1.0, stroke_color=LEARNED, stroke_width=2
            )
            b.set_fill("#0e1116", 1).move_to(c)
            h = T(head, 20, INK, weight="BOLD")
            t = T(body, 14, "#b9c6c8")
            return VGroup(b, VGroup(h, t).arrange(DOWN, buff=0.06).move_to(b))

        lb = box(
            left_c,
            "The threshold",
            "memory · words · categories\ntrust · spot checks · reciprocity",
        )
        rb = box(right_c, "The ledger", "the dark room · teachers\ngain one · the endless game")
        self.cap("Two branches: the threshold and the ledger.")
        self.play(Create(bl), Create(br), run_time=0.9)
        self.play(FadeIn(lb), FadeIn(rb))
        self.say(
            (
                "proved",
                "gate_from_the_trunk  ·  ledger_from_the_trunk  ·  nucleation_is_the_gate",
                True,
            )
        )
        self.wait(1.5)

        cur = T("Currency: checks. A yes/no check is worth at most 1 bit.", 20, SURPRISE).move_to(
            [0.0, 2.6, 0]
        )
        self.cap("Checks are the currency.")
        coins = VGroup(
            *[Dot([x, 3.2, 0], radius=0.09, color=SURPRISE) for x in (-3.4, -1.2, 0.4, 2.1, 3.9)]
        )
        self.add(coins)
        self.event("coins")
        self.play(
            *[
                cn.animate.move_to(
                    [cn.get_x(), 1.2 if abs(cn.get_x()) > 2.5 else -0.2, 0]
                ).set_opacity(0)
                for cn in coins
            ],
            FadeIn(cur, shift=DOWN * 0.2),
            run_time=1.0,
            rate_func=rate_functions.ease_in_quad,
        )
        self.say(("proved", "yes_no_checks_carry_at_most_one_bit", True))
        self.wait(1.2)

        test = T("The test: can two partners keep each other learning forever?", 20, CREATED)
        test.move_to([0.0, 2.15, 0])
        self.cap("And one test: the infinite Turing test.")
        self.play(FadeIn(test, shift=DOWN * 0.2))
        self.say(("interpreted", "strings proved pieces together; no single theorem covers it"))
        self.wait(1.5)

        # beside the tree: the flip
        bx = 5.6
        sap = VGroup(
            Line([bx, top, 0], [bx, top + 1.1, 0], color=RULE, stroke_width=6),
            Line([bx, top + 0.7, 0], [bx + 0.45, top + 1.1, 0], color=RULE, stroke_width=4),
            Line([bx, top + 0.5, 0], [bx - 0.4, top + 0.85, 0], color=RULE, stroke_width=4),
        )
        sap_lbl = T("the flip", 18, RULE).next_to(sap, UP, buff=0.12)
        self.cap("The flip grows beside the tree, not from it.")
        self.play(Create(sap), FadeIn(sap_lbl))
        self.say(("proved", "stale_basin_triggers_flip  ·  not derived from the root", True))
        self.wait(2.0)
        for m in list(self.mobjects):
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)
        self._cap = self._ev = None
        final = T("Can partners keep each other learning forever?", 36, INK, weight="BOLD")
        self.play(FadeIn(final, shift=UP * 0.2), run_time=1.0)
        self.wait(3.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.14, harmonics=(1, 0.5, 0.2))
        for t, kind, _ in events:
            if kind == "plant":
                for k, s in enumerate((0, 4, 7, 12)):
                    mix.pluck(t + 0.12 * k, float(semis(D4, s)), 0.5)
            elif kind == "coins":
                for k in range(5):
                    mix.blip(t + 0.15 * k, float(semis(D6, 2 * k)), 0.3)


# --------------------------------------------------------------------------
# 2. Is the party alive or dead? (the ledger, with a gain)
# --------------------------------------------------------------------------


class AliveOrDead(Explainer):
    """A ring of guests passes a ball of surprise. Each pass, the guest learns a
    share r of it, and the learning stirs up gain x learned of new surprise."""

    R_LEARN = 0.2

    def ring(self, center, n, radius):
        return [
            center
            + radius
            * np.array([np.cos(2 * np.pi * i / n + 0.3), np.sin(2 * np.pi * i / n + 0.3), 0])
            for i in range(n)
        ]

    def passes(self, G, gain, steps, deposit=0.0, every=0):
        out = [G]
        for k in range(steps):
            learned = self.R_LEARN * out[-1]
            nxt = out[-1] - learned + gain * learned
            if every and (k + 1) % every == 0:
                nxt += deposit
            out.append(nxt)
        return out

    def construct(self):
        self.cap("Is the party alive or dead?")
        self.say(("metaphor", "a ring of guests passing a ball of surprise"))
        c = LEFT * 1.8 + DOWN * 0.1
        seats = self.ring(c, 8, 1.7)
        guests = VGroup(*[guest(INK, 0.13).move_to(p) for p in seats])
        G = ValueTracker(10.0)
        pos = ValueTracker(0.0)
        state = {"seats": seats}

        def ball():
            st = state["seats"]
            i = int(np.floor(pos.get_value())) % len(st)
            f = pos.get_value() - np.floor(pos.get_value())
            p = st[i] + (st[(i + 1) % len(st)] - st[i]) * smooth(f)
            p = p + (c - p) * 0.25
            r = 0.08 + 0.42 * np.sqrt(max(G.get_value(), 0) / 10.0)
            return Circle(radius=r, stroke_width=0).set_fill(SURPRISE, 0.85).move_to(p)

        b = always_redraw(ball)
        dim = Rectangle(width=14.5, height=8.2, stroke_width=0).set_fill("#000000", 0)

        def dimmer(m):
            m.set_fill("#000000", 0.55 * (1 - min(G.get_value() / 10.0, 1)))

        dim.add_updater(dimmer)
        dim.set_z_index(5)

        # the gain slider
        sx = 4.4
        track = Line([sx - 1.4, 1.2, 0], [sx + 1.4, 1.2, 0], color=DIM, stroke_width=3)
        gainv = ValueTracker(0.6)
        knob = always_redraw(
            lambda: Dot(
                [sx - 1.4 + 2.8 * gainv.get_value() / 1.4, 1.2, 0], radius=0.13, color=CREATED
            )
        )
        glab = always_redraw(
            lambda: T(f"gain {gainv.get_value():.1f}", 20, CREATED).next_to(track, UP, buff=0.25)
        )
        one = Line(
            [sx - 1.4 + 2.8 / 1.4, 1.05, 0],
            [sx - 1.4 + 2.8 / 1.4, 1.35, 0],
            color=INK,
            stroke_width=2,
        )
        onel = T("1", 14, INK).next_to(one, DOWN, buff=0.06)
        Lc = ValueTracker(0.0)
        cnt = always_redraw(
            lambda: T(f"learned: {Lc.get_value():5.1f} bits", 18, LEARNED, font=MONO).move_to(
                [sx, -0.2, 0]
            )
        )
        expl = T("each pass: learn 20% of it,\nstir up gain × that much again", 15, DIM).move_to(
            [sx, -1.2, 0]
        )
        self.add(dim)
        self.play(
            FadeIn(guests),
            FadeIn(b),
            Create(track),
            FadeIn(one),
            FadeIn(onel),
            FadeIn(knob),
            FadeIn(glab),
            FadeIn(cnt),
            FadeIn(expl),
        )
        self.track("G", lambda: min(G.get_value() / 10.0, 1.2))

        def run(gain, steps, rt_each=0.45):
            for _ in range(steps):
                g = G.get_value()
                learned = self.R_LEARN * g
                self.event("pass", learned=learned)
                self.play(
                    pos.animate.increment_value(1),
                    G.animate.set_value(g - learned + gain * learned),
                    Lc.animate.increment_value(learned),
                    run_time=rt_each,
                )

        self.cap("Each pass, a guest learns a little, and stirs up a little new surprise.", 28)
        run(0.6, 10)
        self.say(
            ("simulated", "gain 0.6, 20% learned per pass; the learning stops near 25 bits"),
            ("proved", "group_learning_is_finite", True),
        )
        self.cap("Below one, the ball shrinks and the room dims.")
        run(0.6, 6, 0.35)
        # more guests
        self.cap("More people don't save it.")
        seats2 = self.ring(c, 14, 2.3)
        guests2 = VGroup(*[guest(INK, 0.13).move_to(p) for p in seats2])
        self.play(Transform(guests, guests2), run_time=0.8)
        state["seats"] = seats2
        run(0.6, 8, 0.3)
        self.say(
            (
                "proved",
                "endless_group_needs_gain_one  ·  however many guests, however arranged",
                True,
            )
        )
        self.wait(0.8)

        # two ways back to life
        self.cap("Two ways back: a gain of one, or new guests who keep arriving.", 28)
        self.play(
            G.animate.set_value(10.0),
            Lc.animate.set_value(0.0),
            gainv.animate.set_value(1.0),
            FadeOut(expl),
            run_time=0.8,
        )
        # second ring on the right, gain 0.6 with arrivals
        c2 = RIGHT * 3.8 + DOWN * 0.1
        self.play(
            *[m.animate.shift(LEFT * 1.6) for m in (guests,)],
            FadeOut(cnt),
            FadeOut(track),
            FadeOut(one),
            FadeOut(onel),
            FadeOut(knob),
            FadeOut(glab),
            run_time=0.6,
        )
        state["seats"] = [p + LEFT * 1.6 for p in seats2]
        c_shift = c + LEFT * 1.6
        seatsR = self.ring(c2, 8, 1.7)
        guestsR = VGroup(*[guest(INK, 0.13).move_to(p) for p in seatsR])
        G2, pos2 = ValueTracker(2.0), ValueTracker(0.0)

        def ball2():
            i = int(np.floor(pos2.get_value())) % 8
            f = pos2.get_value() - np.floor(pos2.get_value())
            p = seatsR[i] + (seatsR[(i + 1) % 8] - seatsR[i]) * smooth(f)
            p = p + (c2 - p) * 0.25
            r = 0.08 + 0.42 * np.sqrt(max(G2.get_value(), 0) / 10.0)
            return Circle(radius=r, stroke_width=0).set_fill(SURPRISE, 0.85).move_to(p)

        b2 = always_redraw(ball2)
        hl = T("gain 1.0", 20, CREATED).move_to(c_shift + UP * 2.75)
        hr = T("gain 0.6, new guests arriving", 20, CREATED).move_to(c2 + UP * 2.4)
        dim.clear_updaters()
        dim.set_fill("#000000", 0)
        self.play(FadeIn(guestsR), FadeIn(b2), FadeIn(hl), FadeIn(hr))
        rng = random.Random(5)
        for k in range(10):
            g1, g2 = G.get_value(), G2.get_value()
            anims = [
                pos.animate.increment_value(1),
                G.animate.set_value(g1),
                pos2.animate.increment_value(1),
                G2.animate.set_value(g2 * (1 - 0.2 * 0.4) + (4.0 if k % 3 == 0 else 0.0)),
            ]
            if k % 3 == 0:
                newg = guest(CREATED, 0.13).move_to(c2 + RIGHT * 2.8 + UP * rng.uniform(-1.5, 1.5))
                self.add(newg)
                anims.append(
                    newg.animate.move_to(
                        c2 + 1.95 * np.array([np.cos(0.5 * k), np.sin(0.5 * k), 0])
                    )
                )
                self.event("arrive")
            self.event("pass", learned=0.2 * g1)
            self.play(*anims, run_time=0.45)
        self.say(
            ("proved", "endless_needs_gain_or_ground", True),
            ("simulated", "the rings and the ball"),
        )
        self.wait(2.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        surprise_voice(mix, np.clip(curve("G"), 0, 1) * 0.8, amp=0.18)
        for t, kind, kw in events:
            if kind == "pass":
                mix.pluck(t, float(semis(D4, 12)), min(0.5, 0.15 + kw.get("learned", 0) * 0.15))
            elif kind == "arrive":
                mix.blip(t, D6, 0.35, pan=0.6)


# --------------------------------------------------------------------------
# 3. The dark room: a guest shuts the door
# --------------------------------------------------------------------------


def house_and_pool(scene):
    """Shared layout for the door scenes: bedroom upstairs left, pool lower right."""
    room = Rectangle(width=3.0, height=2.0, stroke_color=WALL, stroke_width=3).set_fill(
        "#161b22", 1
    )
    room.move_to(LEFT * 4.6 + UP * 1.0)
    room_lbl = T("the quiet bedroom", 17, DIM).next_to(room, UP, buff=0.12)
    hinge = room.get_corner(DOWN + RIGHT) + UP * 0.05
    door_open = Line(hinge, hinge + RIGHT * 0.75, color=INK, stroke_width=5)
    stairs = VGroup(
        *[
            Line(
                hinge + [0.2 + 0.35 * i, -0.3 * i - 0.1, 0],
                hinge + [0.55 + 0.35 * i, -0.3 * i - 0.1, 0],
                color=DIM,
            )
            for i in range(5)
        ]
    )
    p = pool(4.6, 2.4, RIGHT * 0.3 + DOWN * 1.3)
    return room, room_lbl, hinge, door_open, stairs, p


def path_point(pts, u):
    """Point at fraction u along a polyline."""
    pts = [np.array(p, float) for p in pts]
    seg = [np.linalg.norm(b - a) for a, b in zip(pts, pts[1:], strict=False)]
    total = sum(seg)
    d = np.clip(u, 0, 1) * total
    for a, b, s in zip(pts, pts[1:], seg, strict=False):
        if d <= s:
            return a + (b - a) * (d / s if s else 0)
        d -= s
    return pts[-1]


class ShutTheDoor(Explainer):
    def construct(self):
        room, room_lbl, hinge, door, stairs, p = house_and_pool(self)
        self.play(FadeIn(room), FadeIn(room_lbl), Create(stairs), FadeIn(door), Create(p))
        crowd = VGroup(
            *[
                self.wobble(guest(), p.get_center() + [x, y, 0], amp=0.1, speed=2.0)
                for x, y in self.rng.uniform(-1, 1, (9, 2)) * [2.3, 0.85]
            ]
        )
        self.play(FadeIn(crowd))

        u = ValueTracker(0.0)
        route = [
            p.get_center() + RIGHT * 0.9,
            hinge + [2.3, -1.6, 0],
            hinge + [0.4, -0.05, 0],
            room.get_center(),
        ]
        me = Dot(radius=0.15, color=LEARNED)
        me.add_updater(lambda m: m.move_to(path_point(route, u.get_value())))
        ring = always_redraw(lambda: Circle(radius=0.26, color=LEARNED, stroke_width=2).move_to(me))

        def noise_here():
            return 0.85 - 0.75 * smooth(np.clip((u.get_value() - 0.35) / 0.65, 0, 1))

        s0 = noise_here()
        traj = ValueTracker(0.0)
        learned = ValueTracker(0.0)
        traj.add_updater(lambda m: m.set_value(s0 - noise_here()))
        x0 = 3.75
        m1l, m1 = meter("surprise", SURPRISE, [x0, 0.4, 0], value=always_v(noise_here), size=15)
        m2l, m2 = meter(
            "fun, as the\ndrop in one\nsignal", CREATED, [x0 + 1.4, 0.4, 0], value=traj, size=15
        )
        m3l, m3 = meter("learned", LEARNED, [x0 + 2.8, 0.4, 0], value=learned, size=15)
        self.add(traj)
        self.play(
            FadeIn(me),
            FadeIn(ring),
            FadeIn(m1l),
            FadeIn(m1),
            FadeIn(m2l),
            FadeIn(m2),
            FadeIn(m3l),
            FadeIn(m3),
        )
        self.track("s", noise_here)
        self.track("traj", traj.get_value)

        self.cap("Pay a guest for being less surprised than a moment ago...")
        self.say(("metaphor", "the bedroom and the pool"))
        self.play(u.animate.set_value(1.0), run_time=4.5, rate_func=smooth)
        self.cap("Less surprise isn't learning. It got paid and learned nothing.")
        self.say(("proved", "dark_room_pays  ·  trajectory_fun_splits", True))
        self.play(Flash(m2l[0], color=CREATED, line_length=0.3), run_time=0.6)
        self.wait(1.2)
        self.cap("Count fun place by place, and the move pays zero.")
        traj.clear_updaters()
        self.play(traj.animate.set_value(0.0), run_time=1.2)
        self.say(("proved", "fun_bounded_by_regions", True))
        self.wait(1.0)

        # what's left to learn: fed by the party while the door is open
        left = ValueTracker(0.45)
        bx = room.get_right()[0] - 0.4
        fr = Rectangle(width=0.3, height=1.5, stroke_color=DIM, stroke_width=1.5).move_to(
            [bx, room.get_y(), 0]
        )

        def lbar():
            h = max(left.get_value() * 1.5, 0.001)
            return (
                Rectangle(width=0.24, height=h, stroke_width=0)
                .set_fill(CREATED, 0.85)
                .align_to(fr, DOWN)
                .set_x(bx)
            )

        lb = always_redraw(lbar)
        ll = T("left to learn", 14, CREATED).next_to(fr, LEFT, buff=0.12).shift(DOWN * 0.5)
        self.cap("While the door is open, the party keeps sending something new.", 28)
        self.play(FadeIn(fr), FadeIn(lb), FadeIn(ll))
        self.track("left", left.get_value)
        for k in range(3):
            d = Dot(p.get_center() + [0.8 * k - 0.8, 0.3, 0], radius=0.09, color=CREATED)
            self.add(d)
            self.event("deposit")
            self.play(
                d.animate.move_to(fr.get_top()),
                left.animate.increment_value(0.1),
                learned.animate.increment_value(0.05),
                run_time=0.7,
            )
            self.remove(d)
        self.play(door.animate.rotate(np.pi / 2, about_point=hinge), run_time=0.6)
        self.event("door")
        self.cap("Shut the door and the deposits stop. The account runs dry.", 28)
        self.play(
            left.animate.set_value(0.0),
            learned.animate.increment_value(0.2),
            run_time=2.5,
            rate_func=linear,
        )
        me.clear_updaters()
        self.play(me.animate.set_color(FLOOR), run_time=0.8)
        self.say(("proved", "learning_is_fed_by_the_world  ·  uncertainty_ledger", True))
        self.wait(1.2)
        self.cap("The party didn't run out. The learner left it.")
        self.say(
            ("measured", "our early Pokémon learners did exactly this, in the player's bedroom"),
            ("metaphor", "Friston and colleagues' 'dark room problem' (2012), as a party"),
        )
        self.wait(3.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        s = curve("s")
        mix.hiss(0.35 * s)
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        surprise_voice(mix, s, amp=0.2)
        # the unearned fun: a bell climbing as the meter fills
        plucks_from_rises(mix, curve("traj"), root=D6 / 2, step=0.25, gain=0.35)
        for t, kind, _ in events:
            if kind == "door":
                mix.pluck(t, D2 * 2, 0.6, dur=0.4)
            elif kind == "deposit":
                mix.pluck(t + 0.6, float(semis(D4, 7)), 0.4)


class always_v:  # noqa: N801  a ValueTracker-like view of a function
    def __init__(self, fn):
        self.fn = fn

    def get_value(self):
        return self.fn()


# --------------------------------------------------------------------------
# 4. The flip: back to the pool
# --------------------------------------------------------------------------


class BackToThePool(Explainer):
    def construct(self):
        room, room_lbl, hinge, door, stairs, p = house_and_pool(self)
        door.rotate(np.pi / 2, about_point=hinge)
        self.play(FadeIn(room), FadeIn(room_lbl), Create(stairs), FadeIn(door), Create(p))
        # three spots in the pool, with different amounts left to learn
        spots = [
            (p.get_center() + [-1.4, 0.35, 0], 0.32),
            (p.get_center() + [0.2, -0.3, 0], 0.8),
            (p.get_center() + [1.6, 0.45, 0], 0.5),
        ]
        gaps = VGroup(
            *[
                Circle(radius=r, color=CREATED, stroke_width=2).set_fill(CREATED, 0.12).move_to(c)
                for c, r in spots
            ]
        )
        gap_lbl = T("left to learn", 15, CREATED).next_to(gaps[1], DOWN, buff=0.1)

        me = Dot(radius=0.15, color=LEARNED).move_to(room.get_center())
        P = ValueTracker(0.0)
        theta = 0.8
        bx = 5.0
        frame = Rectangle(width=0.6, height=3.0, stroke_color=DIM, stroke_width=1.5).move_to(
            [bx, 0.6, 0]
        )
        th_y = frame.get_bottom()[1] + theta * 3.0
        th_line = Line([bx - 0.55, th_y, 0], [bx + 0.55, th_y, 0], color=SURPRISE)
        th_lbl = T("the line", 15, SURPRISE).next_to(th_line, RIGHT, buff=0.1)

        def pbar():
            h = max(P.get_value() * 3.0, 0.001)
            return (
                Rectangle(width=0.54, height=h, stroke_width=0)
                .set_fill(CREATED, 0.85)
                .align_to(frame, DOWN)
                .set_x(bx)
            )

        bar = always_redraw(pbar)
        blab = T("boredom", 16, CREATED).next_to(frame, DOWN, buff=0.15)
        self.play(
            FadeIn(me), FadeIn(frame), FadeIn(bar), FadeIn(blab), Create(th_line), FadeIn(th_lbl)
        )
        self.track("P", P.get_value)

        self.cap("Boredom adds up while nothing is being learned...")
        self.say(("proved", "stale_basin_triggers_flip", True))
        self.play(P.animate.set_value(0.55), run_time=2.2, rate_func=linear)
        book = T("?", 26, SURPRISE).move_to(room.get_center() + LEFT * 0.9 + UP * 0.4)
        self.play(FadeIn(book, scale=1.5), run_time=0.3)
        self.event("learn")
        self.cap("...and resets the moment real learning happens.")
        self.play(
            Flash(me, color=LEARNED, line_length=0.25),
            FadeOut(book),
            P.animate.set_value(0.0),
            run_time=0.8,
        )
        self.say(("proved", "learning_holds_off_flip", True))
        self.wait(0.6)
        self.cap("Truly stuck, it reaches the line, and the guest flips.")
        self.play(P.animate.set_value(theta), run_time=2.6, rate_func=linear)
        self.event("flip")
        self.play(
            Flash(frame, color=SURPRISE, line_length=0.4),
            door.animate.rotate(-np.pi / 2, about_point=hinge),
            run_time=0.7,
        )
        self.play(FadeIn(gaps), FadeIn(gap_lbl), P.animate.set_value(0.0), run_time=0.7)
        u = ValueTracker(0.0)
        route = [room.get_center(), hinge + [0.4, -0.05, 0], hinge + [2.3, -1.6, 0], spots[1][0]]
        me.add_updater(lambda m: m.move_to(path_point(route, u.get_value())))
        self.cap("A good flip opens the door and goes where there's most left to learn.", 28)
        self.play(u.animate.set_value(1.0), run_time=2.5, rate_func=smooth)
        self.event("learn")
        self.play(
            Flash(me, color=LEARNED, line_length=0.3), gaps[1].animate.scale(0.5), run_time=0.8
        )
        self.say(("proved", "flip_to_a_gap_pays", True))
        self.wait(1.5)

        # the bad flip: forgetting
        for m in list(self.mobjects):
            m.clear_updaters()
        self.play(
            *[FadeOut(m) for m in self.mobjects if m not in (self._cap, self._ev)], run_time=0.6
        )
        self.cap("A bad flip forgets instead, to make the world feel new.")
        cells = VGroup()
        for i in range(10):
            for k in range(5):
                c = Square(0.42, stroke_color="#0e1116", stroke_width=3).set_fill(LEARNED, 0.75)
                c.move_to([-4.2 + 0.46 * i, 1.2 - 0.46 * k, 0])
                cells.add(c)
        map_lbl = T("its map of the world", 16, LEARNED).next_to(cells, DOWN, buff=0.15)
        fun = ValueTracker(0.0)
        fl, fb = meter(
            "fun, as counted", CREATED, [3.0, 0.3, 0], height=2.4, value=fun, maxv=20, size=16
        )
        real = ValueTracker(0.0)
        rl, rb = meter(
            "really new", LEARNED, [5.0, 0.3, 0], height=2.4, value=real, maxv=20, size=16
        )
        self.play(FadeIn(cells), FadeIn(map_lbl), FadeIn(fl), FadeIn(fb), FadeIn(rl), FadeIn(rb))
        rng = random.Random(2)
        wiped = rng.sample(range(50), 15)
        self.event("wipe")
        self.play(*[cells[i].animate.set_fill("#161b22", 1) for i in wiped], run_time=0.7)
        self.cap("Relearning what it threw away pays it twice for one lesson.")
        for j, i in enumerate(wiped):
            if j % 5 == 0:
                self.event("relearn")
            self.play(
                cells[i].animate.set_fill(LEARNED, 0.75),
                fun.animate.increment_value(1.0),
                run_time=0.13,
            )
        self.say(
            ("proved", "forgetting_is_fake_fun", True),
            (
                "measured",
                "a forgetting flip: 5 of 6 runs reached the next town before, 0 of 17 after",
            ),
        )
        self.wait(1.5)
        self.cap("Change where you look. Never what you know.")
        self.wait(2.5)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        Pv = np.clip(curve("P"), 0, 1)
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        trem = 1 + 0.25 * Pv * np.sin(2 * np.pi * 7 * mix.t)
        mix.tone(semis(D4, 7 * Pv), 0.16 * Pv * trem, harmonics=(1, 0.3))
        for t, kind, _ in events:
            if kind == "flip":
                mix.swell(t, D4, 0.5)
            elif kind == "learn":
                mix.pluck(t, float(semis(D4, 12)), 0.6)
            elif kind == "wipe":
                mix.hiss(0.0)
                mix.blip(t, D6 / 2, 0.4)
            elif kind == "relearn":
                mix.pluck(t, float(semis(D4, 7)), 0.3)


# --------------------------------------------------------------------------
# 5. The imitation game, and binding a new sense
# --------------------------------------------------------------------------


class ImitationGame(Explainer):
    def construct(self):

        # the Turing test, sense by sense
        self.cap("The imitation game: a judge, a person and a machine.")
        cur_p = (
            Rectangle(width=2.0, height=4.0, stroke_color=WALL)
            .set_fill(WALL, 0.35)
            .move_to([-5.6, -0.2, 0])
        )
        cur_m = (
            Rectangle(width=2.0, height=4.0, stroke_color=WALL)
            .set_fill(WALL, 0.35)
            .move_to([5.6, -0.2, 0])
        )
        lp = T("a person", 18, INK).next_to(cur_p, UP, buff=0.1)
        lm = T("a machine", 18, INK).next_to(cur_m, UP, buff=0.1)
        judge = Dot(radius=0.2, color=CREATED).move_to([0, 1.7, 0])
        jl = T("the judge", 18, CREATED).next_to(judge, UP, buff=0.1)
        self.play(FadeIn(cur_p), FadeIn(cur_m), FadeIn(lp), FadeIn(lm), FadeIn(judge), FadeIn(jl))

        person = [(0, 0), (1, 1), (1, 1), (0, 0), (0, 0), (1, 1), (0, 0), (1, 1)]
        L = [0, 1, 0, 1, 0, 1, 0, 1]
        V = [1, 1, 0, 0, 1, 1, 0, 0]
        machine = list(zip(L, V, strict=True))
        col = (A_COL, B_COL)

        def msg(pair):
            lips = Circle(radius=0.15, stroke_width=0).set_fill(col[pair[0]], 1)
            voice = Square(0.3, stroke_width=0).set_fill(col[pair[1]], 1)
            return VGroup(lips, voice).arrange(RIGHT, buff=0.35)

        colP, colM = VGroup(), VGroup()
        for i in range(8):
            colP.add(msg(person[i]).move_to([-2.6, 0.9 - 0.43 * i, 0]))
            colM.add(msg(machine[i]).move_to([2.6, 0.9 - 0.43 * i, 0]))
        heads = VGroup(
            T("lips", 14, DIM).move_to([-2.85, 1.35, 0]),
            T("voice", 14, DIM).move_to([-2.27, 1.35, 0]),
            T("lips", 14, DIM).move_to([2.35, 1.35, 0]),
            T("voice", 14, DIM).move_to([2.93, 1.35, 0]),
        )
        self.play(FadeIn(heads))
        for i in range(8):
            a = colP[i].copy().move_to(cur_p)
            b = colM[i].copy().move_to(cur_m)
            self.add(a, b)
            self.event("word")
            self.play(Transform(a, colP[i]), Transform(b, colM[i]), run_time=0.28)
        self.cap("The machine gets the lips right, and the voice right, each on its own.", 28)

        adv = ValueTracker(0.0)
        frame = Rectangle(width=2.6, height=0.32, stroke_color=DIM).move_to([0, -2.55, 0])

        def advbar():
            w = max(adv.get_value() * 2.6, 0.001)
            return (
                Rectangle(width=w, height=0.26, stroke_width=0)
                .set_fill(CREATED, 0.9)
                .align_to(frame, LEFT)
                .set_y(frame.get_y())
            )

        ab = always_redraw(advbar)
        alab = T("how well the judge tells them apart", 15, CREATED).next_to(frame, UP, buff=0.1)
        anum = always_redraw(
            lambda: T(f"{adv.get_value():.2f}", 17, CREATED, font=MONO).next_to(
                frame, RIGHT, buff=0.15
            )
        )
        self.play(FadeIn(frame), FadeIn(ab), FadeIn(alab), FadeIn(anum))
        self.track("adv", adv.get_value)
        # one sense at a time: hide the voices, then the lips
        self.play(*[m[1].animate.set_opacity(0.12) for m in (*colP, *colM)], run_time=0.6)
        self.wait(0.6)
        self.play(
            *[m[1].animate.set_opacity(1) for m in (*colP, *colM)],
            *[m[0].animate.set_opacity(0.12) for m in (*colP, *colM)],
            run_time=0.6,
        )
        self.wait(0.6)
        self.play(*[m[0].animate.set_opacity(1) for m in (*colP, *colM)], run_time=0.4)
        self.cap("Checked one sense at a time, it's a coin flip. Passing ends the learning.", 28)
        self.say(
            (
                "proved",
                "imitation_is_a_nash_equilibrium  ·  "
                "judge_belief_never_moves  ·  senses_match_one_at_a_time",
                True,
            )
        )
        self.wait(2.0)

        # the same stuck place, at a party: two chatbots agreeing
        veil = (
            Rectangle(width=14.5, height=6.4, stroke_width=0)
            .set_fill("#0e1116", 0.88)
            .set_z_index(4)
        )
        self.play(FadeIn(veil), run_time=0.5)
        self.cap("Two chatbots, nobody prompting them.")
        bubbles = VGroup()
        lines = ["You're absolutely right!", "I completely agree!"] * 2
        for i, line in enumerate(lines):
            side = -1 if i % 2 == 0 else 1
            t = T(line, 20, INK)
            bb = RoundedRectangle(
                corner_radius=0.2,
                width=t.width + 0.5,
                height=0.6,
                stroke_color=A_COL if side < 0 else B_COL,
            ).set_fill("#161b22", 1)
            t.move_to(bb)
            g = VGroup(bb, t).move_to([side * 1.8, 1.4 - 0.75 * i, 0]).set_z_index(6)
            bubbles.add(g)
        for i, bub in enumerate(bubbles):
            self.event("word")
            fade = [bubbles[j].animate.set_opacity(0.35) for j in range(i)]
            self.play(FadeIn(bub, shift=UP * 0.15), *fade, run_time=0.5)
        self.cap("Two guests agreeing until the party's over.")
        self.say(
            ("measured", "two chatbots froze into agreement: fitted gain 0.64 to 0.91, below one")
        )
        self.wait(1.5)
        self.play(FadeOut(bubbles), FadeOut(veil), run_time=0.6)

        # bind the two senses
        self.cap("Now the judge binds a new sense: do the lips and the voice agree?", 28)
        links = VGroup(
            *[
                Line(m[0].get_right(), m[1].get_left(), color=INK, stroke_width=2)
                for m in (*colP, *colM)
            ]
        )
        self.play(Create(links), run_time=0.8)
        marks = VGroup()
        for i in range(8):
            for colx, pairs in ((colP, person), (colM, machine)):
                ok = pairs[i][0] == pairs[i][1]
                mk = T("✓" if ok else "✗", 20, LEARNED if ok else FORGOT).next_to(
                    colx[i], RIGHT if colx is colM else LEFT, buff=0.2
                )
                marks.add(mk)
        self.event("bind")
        self.play(FadeIn(marks, lag_ratio=0.05), adv.animate.set_value(0.5), run_time=1.6)
        self.say(("proved", "binding_breaks_the_equilibrium  ·  bound_judge_still_learns", True))
        self.wait(2.0)
        self.cap(
            "The game goes on while someone keeps binding something new, or flips to a new game.",
            26,
        )
        self.say(
            (
                "interpreted",
                "the infinite Turing test as a chain of these games; no single theorem covers it",
            )
        )
        self.wait(3.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        a = np.clip(curve("adv") * 2, 0, 1)
        # the person (left) and the machine (right): one tone while the judge
        # can't tell them apart; an interval opens when it binds the senses
        mix.tone(D4, 0.2, pan=-0.5)
        mix.tone(semis(D4, 4 * a), 0.2, pan=0.5)
        mix.tone(D2, 0.1, harmonics=(1, 0.5))
        for t, kind, _ in events:
            if kind == "word":
                mix.blip(t, D6, 0.3)
            elif kind == "bind":
                mix.pluck(t, float(semis(D4, 12)), 0.7)


# --------------------------------------------------------------------------
# 6. Talking at the party: the gate
# --------------------------------------------------------------------------


class DemonAtTheDoor(Explainer):
    def construct(self):
        self.cap("Every good party has someone at the door.")
        gx = 0.6
        door_top = Line([gx, 2.4, 0], [gx, 0.95, 0], color=INK, stroke_width=5)
        door_bot = Line([gx, -0.15, 0], [gx, -1.6, 0], color=INK, stroke_width=5)
        gl = T("the doorman", 16, CREATED).next_to(door_top, UP, buff=0.1)
        doorman = Dot([gx + 0.3, 0.4, 0], radius=0.14, color=CREATED)
        world = (
            Rectangle(width=13.0, height=0.5, stroke_width=0)
            .set_fill(WOOD, 1)
            .move_to([0, -2.25, 0])
        )
        wl = T("the world: every claim can be checked against it", 15, WOOD_INK).move_to(world)
        me = Dot(radius=0.17, color=LEARNED).move_to([4.6, 0.4, 0])
        mel = T("the learner", 16, LEARNED).next_to(me, DOWN, buff=0.15)
        honest = Dot(radius=0.15, color=A_COL).move_to([-5.2, 1.3, 0])
        conf = Dot(radius=0.15, color=FORGOT).move_to([-5.2, -0.5, 0])
        hl = T("a friend", 16, A_COL).next_to(honest, DOWN, buff=0.12)
        cl = T("a fluent talker", 16, FORGOT).next_to(conf, DOWN, buff=0.12)
        self.play(
            Create(door_top),
            Create(door_bot),
            FadeIn(gl),
            FadeIn(doorman),
            FadeIn(world),
            FadeIn(wl),
            FadeIn(me),
            FadeIn(mel),
            FadeIn(honest),
            FadeIn(conf),
            FadeIn(hl),
            FadeIn(cl),
        )

        trust = {"h": ValueTracker(0.5), "c": ValueTracker(0.5)}

        def tbar(key, dot, col):
            def f():
                v = trust[key].get_value()
                fr = Rectangle(width=1.4, height=0.18, stroke_color=DIM, stroke_width=1).next_to(
                    dot, UP, buff=0.25
                )
                b = (
                    Rectangle(width=max(v * 1.4, 0.001), height=0.14, stroke_width=0)
                    .set_fill(col, 0.9)
                    .align_to(fr, LEFT)
                    .set_y(fr.get_y())
                )
                be = Line(
                    fr.get_left() + RIGHT * 0.7 + UP * 0.14,
                    fr.get_left() + RIGHT * 0.7 + DOWN * 0.14,
                    color=INK,
                    stroke_width=1.5,
                )
                return VGroup(fr, b, be)

            return always_redraw(f)

        th, tc = tbar("h", honest, A_COL), tbar("c", conf, FORGOT)
        tlab = T("earned trust  (the tick: break-even)", 14, DIM).move_to([-5.0, 2.35, 0])
        self.play(FadeIn(th), FadeIn(tc), FadeIn(tlab))
        self.say(("metaphor", "the party and its door"))

        claims_h = ["the water's warm", "cake at six", "Mia's here", "pool's deep"]
        claims_c = ["I know the host", "SQUIRREL", "ASH", "free pizza"]
        ok_c = [False, False, False, True]
        for i in range(4):
            for who, txt, ok, dot, key in (
                ("h", claims_h[i], True, honest, "h"),
                ("c", claims_c[i], ok_c[i], conf, "c"),
            ):
                card = VGroup(T(txt, 16, INK))
                box = RoundedRectangle(
                    corner_radius=0.12,
                    width=card.width + 0.3,
                    height=0.42,
                    stroke_color=A_COL if who == "h" else FORGOT,
                ).set_fill("#161b22", 1)
                card = VGroup(box, card[0].move_to(box)).next_to(dot, RIGHT, buff=0.3)
                self.add(card)
                gate_open = trust[key].get_value() >= 0.5
                self.play(card.animate.move_to([gx - 1.4, dot.get_y(), 0]), run_time=0.45)
                if (i + (who == "c")) % 3 == 1:
                    die = (
                        Square(0.34, stroke_color=INK, stroke_width=2)
                        .set_fill("#161b22", 1)
                        .next_to(card, UP, buff=0.1)
                    )
                    pips = VGroup(
                        *[
                            Dot(die.get_center() + 0.08 * np.array(o), radius=0.03, color=INK)
                            for o in ((-1, -1, 0), (0, 0, 0), (1, 1, 0))
                        ]
                    )
                    self.play(
                        FadeIn(die),
                        FadeIn(pips),
                        Transform(die, die.copy().rotate(np.pi / 2)),
                        run_time=0.35,
                    )
                    self.remove(die, pips)
                mk = T("✓" if ok else "✗", 22, LEARNED if ok else FORGOT).next_to(
                    card, DOWN, buff=0.08
                )
                self.event("check", ok=ok)
                newv = np.clip(trust[key].get_value() + (0.13 if ok else -0.17), 0.05, 0.95)
                self.play(FadeIn(mk), trust[key].animate.set_value(newv), run_time=0.35)
                if gate_open and ok:
                    self.play(
                        FadeOut(mk),
                        card.animate.move_to(me.get_center()).scale(0.3).set_opacity(0),
                        run_time=0.45,
                    )
                    self.play(Flash(me, color=LEARNED, line_length=0.2), run_time=0.3)
                elif gate_open:
                    self.play(
                        FadeOut(mk),
                        card.animate.move_to(me.get_center()).scale(0.3).set_opacity(0),
                        run_time=0.45,
                    )
                else:
                    self.play(
                        FadeOut(mk), card.animate.shift(LEFT * 1.0).set_opacity(0), run_time=0.4
                    )
            if i == 0:
                self.cap(
                    "Talk that doesn't depend on the world teaches nothing, however confident.", 27
                )
                self.say(("proved", "independent_talk_carries_no_ground", True))
            if i == 2:
                self.cap(
                    "Some claims get checked at random, so lying where nobody looks doesn't pay.",
                    27,
                )
                self.say(("proved", "spot_checks_deter_lies", True))
            if i == 1:
                self.cap(
                    "The gate listens only as much as a speaker's checked claims have earned.", 27
                )
                self.say(
                    (
                        "proved",
                        "gate_is_best_trust  ·  gate_never_hurts  ·  gated_judge_keeps_gain",
                        True,
                    )
                )
        self.say(
            (
                "measured",
                "our Pokémon learner's AI partner: ~900 messages a game, "
                "called Squirtle 'SQUIRREL'; no word got grounded",
            )
        )
        self.wait(2.0)

        # over generations
        for m in list(self.mobjects):
            m.clear_updaters()
        self.play(
            *[FadeOut(m) for m in self.mobjects if m not in (self._cap, self._ev)], run_time=0.6
        )
        self.cap("With a doorman, made-up talk dies out.")
        g = ValueTracker(0.0)

        def pops(x0, gated):
            end = (0.9, 0.06, 0.04) if gated else (0.3, 0.55, 0.15)
            start = (0.5, 0.25, 0.25)
            cols = (A_COL, FORGOT, RULE)

            def f():
                t = smooth(g.get_value())
                vals = [a0 + (a1 - a0) * t for a0, a1 in zip(start, end, strict=True)]
                grp = VGroup()
                for k, (v, c) in enumerate(zip(vals, cols, strict=True)):
                    r = Rectangle(width=0.9, height=max(v * 3.2, 0.01), stroke_width=0).set_fill(
                        c, 0.85
                    )
                    r.move_to([x0 + (k - 1) * 1.1, -1.6 + v * 1.6, 0])
                    grp.add(r)
                return grp

            return always_redraw(f)

        pg, pu = pops(-3.2, True), pops(3.2, False)
        lab = VGroup(
            T("with a doorman", 20, INK).move_to([-3.2, 2.3, 0]),
            T("no doorman", 20, INK).move_to([3.2, 2.3, 0]),
            *[
                T(nm, 15, c).move_to([x + (k - 1) * 1.1, -1.9, 0])
                for x in (-3.2, 3.2)
                for k, (nm, c) in enumerate(
                    (("grounded", A_COL), ("mimic", FORGOT), ("made up", RULE))
                )
            ],
        )
        self.play(FadeIn(pg), FadeIn(pu), FadeIn(lab))
        self.play(g.animate.set_value(1.0), run_time=3.0)
        self.say(
            (
                "proved",
                "gated_replicator_drops_the_ungrounded  ·  ungated_replicator_feeds_the_mimic",
                True,
            ),
            ("simulated", "the bar heights are a picture; the theorems give the direction"),
        )
        self.wait(1.5)
        self.cap("Reality is what survives checks.")
        self.wait(2.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        for t, kind, kw in events:
            if kind == "check":
                if kw.get("ok"):
                    mix.pluck(t, float(semis(D4, 7)), 0.5)
                else:
                    mix.blip(t, float(semis(D4, 1)), 0.35)


# --------------------------------------------------------------------------
# 7. Old friends need fewer words
# --------------------------------------------------------------------------


class OldFriends(Explainer):
    def construct(self):
        self.cap("Two conversations at the same party.")
        cL, cR = LEFT * 3.6, RIGHT * 3.6
        hdr = VGroup(
            T("just met: all agreement", 20, FORGOT).move_to(cL + UP * 2.5),
            T("old friends", 20, LEARNED).move_to(cR + UP * 2.5),
        )
        a1, a2 = (
            Dot(cL + LEFT * 1.6 + UP * 1.7, radius=0.15, color=A_COL),
            Dot(cL + RIGHT * 1.6 + UP * 1.7, radius=0.15, color=B_COL),
        )
        b1, b2 = (
            Dot(cR + LEFT * 1.6 + UP * 1.7, radius=0.15, color=A_COL),
            Dot(cR + RIGHT * 1.6 + UP * 1.7, radius=0.15, color=B_COL),
        )
        self.play(FadeIn(hdr), FadeIn(VGroup(a1, a2, b1, b2)))
        stuck = [
            "totally",
            "so",
            "true",
            "you're",
            "right",
            "absolutely",
            "same",
            "right",
            "so",
            "true",
        ]
        friend_n = [8, 5, 3, 1, 0, 0]
        wl, wr = ValueTracker(0), ValueTracker(0)
        cntL = always_redraw(
            lambda: T(f"words so far: {int(wl.get_value())}", 17, FORGOT, font=MONO).move_to(
                cL + DOWN * 2.2
            )
        )
        cntR = always_redraw(
            lambda: T(f"words so far: {int(wr.get_value())}", 17, LEARNED, font=MONO).move_to(
                cR + DOWN * 2.2
            )
        )
        self.play(FadeIn(cntL), FadeIn(cntR))
        friend_words = ["remember", "that", "time", "at", "the", "lake", "when", "you"]
        histL, histR = [], []

        def bubble(text, col, c, dim=False):
            t = T(text, 15, DIM if dim else INK)
            box = RoundedRectangle(
                corner_radius=0.15, width=t.width + 0.4, height=0.5, stroke_color=col
            )
            box.set_fill("#161b22", 1)
            return VGroup(box, t.move_to(box)).move_to(c + UP * 0.9)

        for turn in range(6):
            n = friend_n[turn]
            gl_ = bubble(" ".join(stuck[:8]), FORGOT, cL)
            if n:
                gr_ = bubble(" ".join(friend_words[:n]) + ("..." if n < 8 else ""), LEARNED, cR)
            else:
                gr_ = bubble("(a look)", LEARNED, cR, dim=True)
            anims = [wl.animate.increment_value(8), wr.animate.increment_value(n)]
            for hist in (histL, histR):
                for age, old in enumerate(reversed(hist)):
                    if age >= 2:
                        anims.append(FadeOut(old))
                    else:
                        anims.append(old.animate.shift(DOWN * 0.65).set_opacity(0.35 - 0.15 * age))
            for _ in range(8):
                self.event("wordL")
            for _ in range(n):
                self.event("wordR")
            self.play(
                FadeIn(gl_, shift=DOWN * 0.1), FadeIn(gr_, shift=DOWN * 0.1), *anims, run_time=0.8
            )
            for hist in (histL, histR):
                while len(hist) > 2:
                    hist.pop(0)
            histL.append(gl_)
            histR.append(gr_)
            if turn == 1:
                self.cap("Small talk that's all agreement: the same words every turn, forever.", 28)
                self.say(("proved", "stuck_equilibrium_costs_words_forever", True))
            if turn == 3:
                self.cap(
                    "With old friends every message is already predicted, so the words fall away.",
                    27,
                )
                self.say(("proved", "grounded_equilibrium_needs_no_words", True))
        self.event("laugh")
        self.play(
            Flash(b1, color=LEARNED, line_length=0.25),
            Flash(b2, color=LEARNED, line_length=0.25),
            run_time=0.8,
        )
        self.wait(1.2)
        self.cap("Neither pays fun any more, so both flip: the friends go find a new game.", 28)
        self.say(
            ("proved", "stale_basin_triggers_flip", True),
            ("metaphor", "small talk and old friends"),
        )
        self.play(*[FadeOut(h) for h in histR], run_time=0.5)
        game = (
            Circle(radius=0.55, color=CREATED, stroke_width=3)
            .set_fill(CREATED, 0.12)
            .move_to(cR + DOWN * 0.4)
        )
        gl2 = T("a new game", 15, CREATED).next_to(game, DOWN, buff=0.1)
        self.event("flip")
        self.play(FadeIn(game), FadeIn(gl2), run_time=0.5)
        self.play(
            b1.animate.move_to(game.get_center() + LEFT * 0.22),
            b2.animate.move_to(game.get_center() + RIGHT * 0.22),
            run_time=1.4,
        )
        self.wait(2.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.1, harmonics=(1, 0.5))
        rng = np.random.default_rng(1)
        for t, kind, _ in events:
            if kind == "wordL":
                mix.blip(t + rng.uniform(0, 0.7), D6, 0.25, pan=-0.6)
            elif kind == "wordR":
                mix.blip(t + rng.uniform(0, 0.7), float(semis(D6, 4)), 0.25, pan=0.6)
            elif kind == "laugh":
                for k, s in enumerate((0, 4, 7)):
                    mix.pluck(t + 0.08 * k, float(semis(D4, s + 12)), 0.45, pan=0.6)
            elif kind == "flip":
                mix.swell(t, D4, 0.4, pan=0.6)


# --------------------------------------------------------------------------
# 8. Learning in the deep end
# --------------------------------------------------------------------------


class DeepEnd(Explainer):
    def construct(self):
        shallow = (
            RoundedRectangle(corner_radius=0.3, width=5.0, height=2.6)
            .set_fill(WATER, 0.18)
            .set_stroke(A_COL, 3)
        )
        shallow.move_to(LEFT * 4.0 + UP * 0.2)
        deep = (
            RoundedRectangle(corner_radius=0.3, width=6.4, height=2.6)
            .set_fill(DEEP, 0.45)
            .set_stroke(A_COL, 3)
        )
        deep.next_to(shallow, RIGHT, buff=0.0)
        sl = T("shallow end", 16, DIM).next_to(shallow, UP, buff=0.1)
        dl = T("deep end", 16, DIM).next_to(deep, UP, buff=0.1)
        self.cap("For weeks we taught our Pokémon learner in the shallow end.")
        self.play(FadeIn(shallow), FadeIn(deep), FadeIn(sl), FadeIn(dl))
        me = Dot(radius=0.16, color=LEARNED).move_to(shallow.get_center())
        names = ["a map", "a planner", "button macros", "a story-text reader"]
        offs = [
            UP * 0.75 + LEFT * 1.2,
            UP * 0.75 + RIGHT * 1.2,
            DOWN * 0.75 + LEFT * 1.2,
            DOWN * 0.75 + RIGHT * 1.2,
        ]
        floats = VGroup()
        for nm, o in zip(names, offs, strict=True):
            ring = Circle(radius=0.2, color=SURPRISE, stroke_width=6).move_to(
                me.get_center() + o * 0.45
            )
            lab = T(nm, 15, SURPRISE).next_to(ring, o / np.linalg.norm(o), buff=0.08)
            floats.add(VGroup(ring, lab))
        self.play(FadeIn(me), FadeIn(floats, lag_ratio=0.2))
        tally1 = T("with floaties: 0 to 2 of 3 runs reached Route 1", 20, INK).move_to(DOWN * 1.75)
        self.play(FadeIn(tally1))
        self.say(("measured", "the harness runs: a map, a planner, macros and a text reader"))
        self.wait(1.2)

        self.cap("Then we took them all away and dropped it in the deep end.")
        self.event("drop")
        self.play(
            *[
                f.animate.shift(UP * 0.6 + o * 0.3).set_opacity(0)
                for f, o in zip(floats, offs, strict=True)
            ],
            run_time=0.7,
        )
        self.play(
            me.animate.move_to(deep.get_center() + LEFT * 2.4 + DOWN * 0.6),
            run_time=1.0,
            rate_func=rate_functions.ease_in_out_back,
        )
        # an abstract screen of pixels and four buttons: all it gets
        rng = np.random.default_rng(5)
        shades = ["#0f2a17", "#24563a", "#5f8f4e", "#a9c47f"]
        screen = VGroup()
        for i in range(14):
            for k in range(10):
                c = Square(0.17, stroke_width=0).set_fill(shades[rng.integers(0, 4)], 1)
                c.move_to([1.1 + 0.17 * i, 0.95 - 0.17 * k, 0])
                screen.add(c)
        frame = RoundedRectangle(
            corner_radius=0.1, width=2.75, height=2.05, stroke_color=INK, stroke_width=2
        ).move_to(screen)
        btns = VGroup(
            *[Circle(radius=0.11, color=INK, stroke_width=2).set_fill(DIM, 0.4) for _ in range(4)]
        ).arrange(RIGHT, buff=0.18)
        btns.next_to(frame, DOWN, buff=0.12)
        only = T("only the pixels and the buttons", 15, INK).next_to(btns, DOWN, buff=0.08)
        self.play(FadeIn(screen), Create(frame), FadeIn(btns), FadeIn(only))
        self.track("deep", lambda: 1.0)
        name = T("", 22)
        for k in range(1, 8):
            nn = (
                T("NAME: " + "AAAAAAI"[:k], 18, CREATED, font=MONO)
                .next_to(frame, LEFT, buff=0.3)
                .align_to(frame, UP)
            )
            self.event("press")
            if k == 1:
                name = nn
                self.add(name)
                self.play(Flash(btns[0], color=CREATED, line_length=0.12), run_time=0.22)
            else:
                self.play(
                    Transform(name, nn),
                    Flash(btns[0], color=CREATED, line_length=0.12),
                    run_time=0.22,
                )
        self.cap("It named itself by mashing A, picked a starter, and walked out of the house.", 27)
        self.wait(0.8)
        tally2 = T(
            "from pixels alone: 9 of 9 runs reached Route 1", 20, LEARNED, weight="BOLD"
        ).move_to(DOWN * 1.75)
        self.play(Transform(tally1, tally2))
        self.say(("measured", "9 runs from power-on: 3 alone, 3 with each of two partners"))
        self.wait(2.0)

        # company: who helped
        for m in list(self.mobjects):
            m.clear_updaters()
        self.play(
            *[FadeOut(m) for m in self.mobjects if m not in (self._cap, self._ev)], run_time=0.6
        )
        self.cap("And company helped. Steps to reach Route 1 (fewer is faster):")
        arms = [
            ("alone", 66000, INK),
            ("a partner splashing random symbols", 44000, CREATED),
            ("an AI partner describing the screen in English", 61000, A_COL),
        ]
        prog = ValueTracker(0.0)
        rows = VGroup()
        bars = []
        x0, scale = -4.0, 8.0 / 70000
        for i, (nm, n, c) in enumerate(arms):
            y = 1.3 - 1.25 * i
            lab = T(nm, 18, c).move_to([x0, y + 0.38, 0], aligned_edge=LEFT)
            rows.add(lab)

            def mk(n=n, c=c, y=y):
                w = max(min(prog.get_value(), n) * scale, 0.001)
                r = Rectangle(width=w, height=0.32, stroke_width=0).set_fill(c, 0.85)
                r.move_to([x0 + w / 2, y, 0])
                lbl = T(f"{int(min(prog.get_value(), n)):,}", 16, c, font=MONO).next_to(
                    r, RIGHT, buff=0.12
                )
                return VGroup(r, lbl)

            bars.append(always_redraw(mk))
        self.play(FadeIn(rows), *[FadeIn(b) for b in bars])
        self.track("race", lambda: prog.get_value() / 66000)
        self.play(prog.animate.set_value(66000), run_time=3.5, rate_func=linear)
        self.cap("What helped was being poked, not being told.")
        self.say(
            (
                "measured",
                "3 runs per arm, so treat the ordering as a hint; every "
                "random-partner run beat every solo run",
            )
        )
        self.wait(3.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        mix.tone(D2 * 1.5, 0.08 * curve("deep"), harmonics=(1, 0.3))
        for t, kind, _ in events:
            if kind == "drop":
                mix.swell(t, D4, 0.35)
            elif kind == "press":
                mix.blip(t, D6, 0.35)


# --------------------------------------------------------------------------
# Slot 2. The surprise party: fun is surprise going down; subtract the floor
# --------------------------------------------------------------------------


class SurpriseParty(Explainer):
    def construct(self):
        from manim import Axes, FullScreenRectangle

        ax = Axes(
            x_range=[0, 10, 1],
            y_range=[0, 5, 1],
            x_length=5.6,
            y_length=3.2,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        ).move_to(LEFT * 3.4 + DOWN * 0.2)
        yl = T("surprise", 16, SURPRISE).next_to(ax.y_axis, UP, buff=0.1)
        xl = T("time", 16, DIM).next_to(ax.x_axis, DOWN, buff=0.1).align_to(ax.x_axis, RIGHT)
        floor = 0.9

        def f(t):
            return floor if t < 1 else floor + 3.6 * np.exp(-0.9 * (t - 1))

        lights = FullScreenRectangle().set_fill(INK, 0.9).set_stroke(width=0)
        self.wait(0.6)
        self.event("lights")
        self.add(lights)
        self.play(FadeOut(lights), run_time=0.5)
        self.cap("Surprise: the lights come on and nothing fits.")
        fl = ax.plot(lambda t: floor, x_range=[0, 10], color=FLOOR)
        fll = T("floor", 15, FLOOR).next_to(fl, DOWN, buff=0.08).align_to(fl, RIGHT)
        self.play(Create(ax), FadeIn(yl), FadeIn(xl), Create(fl), FadeIn(fll), run_time=0.8)
        x = ValueTracker(0.0)
        live = always_redraw(
            lambda: ax.plot(
                f, x_range=[0, max(x.get_value(), 0.02)], color=SURPRISE, stroke_width=5
            )
        )
        self.add(live)
        self.track("s", lambda: (f(x.get_value()) - floor) / 3.6)
        self.play(x.animate.set_value(1.05), run_time=0.6, rate_func=linear)
        self.cap("Then it clicks. Fun is surprise going down.")
        self.play(x.animate.set_value(10), run_time=3.0, rate_func=linear)
        curve = ax.plot(f, x_range=[0, 10], color=SURPRISE, stroke_width=5)
        area = ax.get_area(curve, x_range=[1, 10], bounded_graph=fl, color=LEARNED, opacity=0.4)
        al = T("fun", 20, LEARNED).move_to(ax.c2p(2.3, 1.6))
        self.play(FadeIn(area), FadeIn(al))
        self.say(("proved", "fun_bounded_by_resolvable_surprise", True))
        self.wait(1.0)

        # the static TV
        tv = RoundedRectangle(
            corner_radius=0.15, width=2.2, height=1.6, stroke_color=INK, stroke_width=2
        ).move_to(RIGHT * 1.6 + UP * 1.2)

        def static():
            rr = np.random.default_rng(int(self.clock.get_value() * 24))
            g = VGroup()
            for px, py in rr.uniform(-1, 1, (70, 2)) * [1.0, 0.7]:
                g.add(
                    Dot(tv.get_center() + [px, py, 0], radius=0.035, color=INK).set_opacity(
                        rr.random()
                    )
                )
            return g

        st = always_redraw(static)
        ax2 = Axes(
            x_range=[0, 10, 1],
            y_range=[0, 2, 1],
            x_length=4.2,
            y_length=1.6,
            tips=False,
            axis_config={"color": DIM, "include_ticks": False},
        )
        ax2.move_to(RIGHT * 4.5 + DOWN * 0.9)
        rr = np.random.default_rng(3)
        jit = floor * 0.9 + 0.35 * rr.random(41)
        ts = np.linspace(0, 10, 41)
        x2 = ValueTracker(0.0)

        def jline():
            n = max(int(x2.get_value() / 10 * 40) + 1, 2)
            m = VMobject(stroke_color=SURPRISE, stroke_width=3)
            m.set_points_as_corners([ax2.c2p(ts[i], jit[i]) for i in range(n)])
            return m

        jl = always_redraw(jline)
        drops = np.concatenate([[0], np.maximum(jit[:-1] - jit[1:], 0)])
        cum = np.cumsum(drops)
        counting = ValueTracker(1.0)
        held = {"v": 0.0}

        def count_val():
            n = max(int(x2.get_value() / 10 * 40), 0)
            if counting.get_value() > 0.5:
                held["v"] = cum[n]
            return held["v"]

        cnt = always_redraw(
            lambda: T(f"paid so far: {count_val():.2f}", 17, CREATED, font=MONO).next_to(
                ax2, DOWN, buff=0.15
            )
        )
        tvl = T("static", 15, DIM).next_to(tv, UP, buff=0.08)
        self.cap("Static never goes down. But count only its drops...")
        self.play(FadeIn(tv), FadeIn(st), FadeIn(tvl), Create(ax2), FadeIn(jl), FadeIn(cnt))
        self.track("noise", lambda: 1.0)
        self.play(x2.animate.set_value(5.0), run_time=2.5, rate_func=linear)
        self.say(
            ("proved", "raw_surprise_pays_the_noisy_tv  ·  jitter_earns_resolution_strokes", True)
        )
        self.cap("...and the static pays you forever. Subtract the floor first.")
        counting.set_value(0.0)
        self.play(x2.animate.set_value(10.0), run_time=2.5, rate_func=linear)
        self.say(("proved", "noisy_tv_pays_no_fun", True))
        self.wait(2.0)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        surprise_voice(mix, curve("s"), amp=0.22)
        plucks_from_rises(mix, curve("s"), sign=-1.0, step=0.18)
        mix.hiss(0.2 * curve("noise"))
        for t, kind, _ in events:
            if kind == "lights":
                mix.swell(t - 0.4, D4, 0.5, dur=1.0)


# --------------------------------------------------------------------------
# Slot 3. The guest list: keep what pays
# --------------------------------------------------------------------------


class GuestList(Explainer):
    def construct(self):
        tags = [
            ("Mia's phone number", 1.30),
            ("a pizza place called once", 0.35),
            ("the way home", 1.55),
            ("a stranger's name", 0.25),
            ("how to swim", 1.15),
            ("a joke from one party", 0.55),
        ]
        upkeep = 0.75  # upkeep + floor, in the same units as uses x saving
        x0, w = -1.2, 4.6
        up_x = x0 + w * upkeep / 1.6
        uline = Line([up_x, 2.4, 0], [up_x, -2.6, 0], color=FLOOR, stroke_width=3)
        ulab = T("upkeep", 16, FLOOR).next_to(uline, UP, buff=0.08)
        uh = T("uses × saving", 16, LEARNED).move_to([x0 + 0.2, 2.5, 0])
        t = ValueTracker(0.0)
        rows = VGroup()
        bars = []
        for i, (nm, rate) in enumerate(tags):
            y = 1.85 - 0.85 * i
            box = RoundedRectangle(
                corner_radius=0.12, width=3.9, height=0.55, stroke_color=INK, stroke_width=1.5
            ).set_fill("#161b22", 1)
            box.move_to([-4.4, y, 0])
            lab = T(nm, 17, INK).move_to(box)
            rows.add(VGroup(box, lab))

            def mk(rate=rate, y=y):
                v = min(rate * t.get_value(), 1.6)
                ww = max(v / 1.6 * w, 0.001)
                col = LEARNED if v > upkeep else DIM
                return (
                    Rectangle(width=ww, height=0.3, stroke_width=0)
                    .set_fill(col, 0.85)
                    .move_to([x0 + ww / 2, y, 0])
                )

            bars.append(always_redraw(mk))
        self.cap("Every party has a guest list. So does your memory.")
        self.say(("metaphor", "the guest list"))
        self.play(
            FadeIn(rows, lag_ratio=0.1),
            Create(uline),
            FadeIn(ulab),
            FadeIn(uh),
            *[FadeIn(b) for b in bars],
        )
        self.track("t", t.get_value)
        self.cap("Keep it while uses × saving beats the upkeep. Otherwise drop it.", 28)
        self.play(t.animate.set_value(1.0), run_time=4.0, rate_func=linear)
        self.event("sort")
        kept = [i for i, (_, r) in enumerate(tags) if r > upkeep]
        dropped = [i for i in range(len(tags)) if i not in kept]
        crystals = VGroup(*[T("✻", 24, LEARNED).next_to(rows[i], LEFT, buff=0.15) for i in kept])
        self.play(
            *[rows[i][0].animate.set_stroke(LEARNED, 3) for i in kept],
            *[FadeIn(c, scale=0.5) for c in crystals],
            *[rows[i].animate.set_opacity(0.2) for i in dropped],
            *[bars[i].animate.set_opacity(0.2) for i in dropped],
            run_time=1.0,
        )
        self.say(("proved", "keep_what_pays_is_best  ·  pattern_nucleates_iff", True))
        self.wait(1.5)
        new = T("a friend's stories", 17, INK).move_to(rows[0][1])
        self.cap("Keeping a memory and trusting a friend are the same switch.")
        self.play(
            Transform(rows[0][1], new), Flash(rows[0], color=LEARNED, line_length=0.2), run_time=1.0
        )
        self.say(("proved", "gate_from_the_trunk  ·  gate_is_best_trust", True))
        self.wait(2.5)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        mix.tone(D2, 0.12, harmonics=(1, 0.5))
        for t, kind, _ in events:
            if kind == "sort":
                for k, s in enumerate((0, 4, 7)):
                    mix.pluck(t + 0.1 * k, float(semis(D2 * 2, s)), 0.6)


# --------------------------------------------------------------------------
# Slot 9. Vibes: contagious laughter, and falling into a rhythm (HKB)
# --------------------------------------------------------------------------


class Vibes(Explainer):
    def construct(self):
        # an audience; a laugh makes the neighbours more likely to laugh next
        seats = [
            np.array([-5.2 + 0.62 * i, 1.4 - 0.55 * k, 0]) for k in range(4) for i in range(18)
        ]
        aud = VGroup(*[Dot(p, radius=0.09, color=DIM) for p in seats])
        self.cap("A party's mood is real, and partly countable.")
        self.play(FadeIn(aud))
        rng = random.Random(11)
        lit = {rng.randrange(len(seats))}
        for wave in range(5):
            self.event("laugh")
            self.play(*[aud[i].animate.set_color(CREATED).scale(1.4) for i in lit], run_time=0.3)
            self.play(*[aud[i].animate.set_color(DIM).scale(1 / 1.4) for i in lit], run_time=0.3)
            nxt = set()
            for i in lit:
                for j in range(len(seats)):
                    if j != i and np.linalg.norm(seats[j] - seats[i]) < 0.9 and rng.random() < 0.55:
                        nxt.add(j)
            lit = nxt or {rng.randrange(len(seats))}
            if wave == 1:
                self.cap("The best predictor of the next laugh is the last one.")
                self.say(
                    (
                        "measured",
                        "our laughter test: recent laughter beat anything about the words",
                    ),
                    ("simulated", "the spreading dots are a picture of that, not data"),
                )
        self.play(FadeOut(aud))

        # two rhythms: HKB relative phase, dphi/dt = dw - a sin(phi) - 2b sin(2 phi)
        cA, cB = LEFT * 2.2 + DOWN * 0.1, RIGHT * 2.2 + DOWN * 0.1
        rA = Circle(radius=1.0, color=DIM, stroke_width=1.5).move_to(cA)
        rB = Circle(radius=1.0, color=DIM, stroke_width=1.5).move_to(cB)
        thA, thB = ValueTracker(0.0), ValueTracker(2.0)
        dA = always_redraw(
            lambda: Dot(
                cA + [np.cos(thA.get_value()), np.sin(thA.get_value()), 0],
                radius=0.16,
                color=LEARNED,
            )
        )
        dB = always_redraw(
            lambda: Dot(
                cB + [np.cos(thB.get_value()), np.sin(thB.get_value()), 0],
                radius=0.16,
                color=SURPRISE,
            )
        )
        state = {"w": 3.0, "dw": 0.9, "k": 0.0, "ratio": 1.0}

        def step(dt):
            if dt == 0:
                return
            for _ in range(4):
                h = dt / 4
                phi = thB.get_value() - thA.get_value()
                a = state["k"]
                b = a * state["ratio"]
                dphi = state["dw"] - a * np.sin(phi) - 2 * b * np.sin(2 * phi)
                thA.increment_value(state["w"] * h)
                thB.increment_value((state["w"] + dphi) * h)

        self.add_updater(step)

        def rel():
            return float(np.cos(thB.get_value() - thA.get_value()))

        self.track("phiA", lambda: thA.get_value())
        self.track("phiB", lambda: thB.get_value())
        lab = always_redraw(
            lambda: T(
                "together" if rel() > 0.9 else ("in turns" if rel() < -0.9 else "drifting"), 20, INK
            ).move_to(DOWN * 1.8)
        )
        self.cap("Two people fall into a shared beat.")
        self.play(FadeIn(rA), FadeIn(rB), FadeIn(dA), FadeIn(dB), FadeIn(lab))
        self.wait(2.5)
        self.cap("Coupled, they lock: here, taking turns.")
        state.update(dw=0.0, k=1.0, ratio=1.0)
        thB.set_value(thA.get_value() + 2.6)
        self.wait(3.0)
        self.say(
            (
                "proved",
                "in_phase_holds_iff  ·  the HKB model (Haken, Kelso "
                "and Bunz 1985); outside the tree",
                True,
            )
        )
        self.cap("Speed up, and turn-taking snaps to moving together.")
        state.update(w=5.5, k=2.5, ratio=0.1)
        thB.increment_value(0.6)
        self.wait(3.5)
        self.remove_updater(step)
        bubble = (
            RoundedRectangle(corner_radius=0.2, width=3.2, height=0.6, stroke_color=INK)
            .set_fill("#161b22", 1)
            .move_to(UP * 1.6)
        )
        words = (
            VGroup(*[T(wd, 17, INK) for wd in ["you", "know", "what", "I", "mean"]])
            .arrange(RIGHT, buff=0.12)
            .move_to(bubble)
        )
        self.cap("Friends fall into a rhythm, and the words drop away.")
        self.play(FadeIn(bubble), FadeIn(words))
        self.say(("metaphor", "a rhythm between friends"))
        self.play(
            *[wd.animate.shift(DOWN * 0.8).set_opacity(0) for wd in words],
            lag_ratio=0.2,
            run_time=2.0,
        )
        self.play(FadeOut(bubble))
        self.wait(1.5)
        self.end()

    @staticmethod
    def score(mix, curve, events):
        from sonify import ticks_from_phase

        mix.tone(D2, 0.1, harmonics=(1, 0.5))
        ticks_from_phase(mix, curve("phiA"), float(semis(D4, 0)), 0.35, pan=-0.6)
        ticks_from_phase(mix, curve("phiB"), float(semis(D4, 7)), 0.35, pan=0.6)
        rng = np.random.default_rng(2)
        for t, kind, _ in events:
            if kind == "laugh":
                for _ in range(5):
                    mix.blip(
                        t + rng.uniform(0, 0.25),
                        float(semis(D6, rng.integers(0, 7))),
                        0.2,
                        pan=rng.uniform(-1, 1),
                    )
