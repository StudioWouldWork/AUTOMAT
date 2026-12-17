"""Two parties talk in lawlang, and the shared picture settles.

Each side means something by every term (its view). On each turn it says
only what it still finds surprising, in the language and nothing else; the
listener learns from it. Teal is A's view, orange is B's. Where they agree,
the two drawings coincide. When both go quiet, the words fade and the
picture stops changing: the grounded equilibrium.

    manim -qh duplex.py Duplex        # two learners: silence
    manim -qh duplex.py DuplexStuck   # two non-learners: words forever
"""

import numpy as np
from laws import CREATED, DIM, FLOOR, LEARNED, MONO, SURPRISE, T, caption, theorem_tag
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Axes,
    Circle,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Rectangle,
    Scene,
    Transform,
    VGroup,
)
from sonify import D2, D4, D6, Sonic, semis

from automat.lawlang import TERMS, Party, duplex

COLORS = {"A": LEARNED, "B": SURPRISE}
CELLS = {
    "surprise": LEFT * 2.1 + UP * 0.9,
    "keep": RIGHT * 2.1 + UP * 0.9,
    "phase": LEFT * 2.1 + DOWN * 1.7,
    "flip": RIGHT * 2.1 + DOWN * 1.7,
}
CW, CH = 3.4, 2.0


def start_views():
    a = {
        "surprise": {"start": 4.6, "floor": 0.4},
        "keep": {"n": 1.0, "saved": 1.0, "upkeep": 3.0, "floor": 1.0},
        "phase": {"phi": -2.6, "a": 1.0, "b": 0.1},
        "flip": {"pressure": 2.0, "theta": 6.0},
    }
    b = {
        "surprise": {"start": 2.2, "floor": 1.6},
        "keep": {"n": 9.0, "saved": 1.0, "upkeep": 3.0, "floor": 1.0},
        "phase": {"phi": 2.2, "a": 1.0, "b": 0.1},
        "flip": {"pressure": 9.0, "theta": 6.0},
    }
    return a, b


def cell_axes(name):
    return Axes(
        x_range=[0, 1, 1],
        y_range=[0, 1, 1],
        x_length=CW,
        y_length=CH,
        tips=False,
        axis_config={"stroke_opacity": 0},
    ).move_to(CELLS[name])


def glyph(name, args, color):
    ax = cell_axes(name)
    if name == "surprise":
        s0, f = args["start"] / 5, args["floor"] / 5
        curve = ax.plot(
            lambda x: f + (s0 - f) * np.exp(-5 * x), x_range=[0, 1], color=color, stroke_width=4
        )
        fl = DashedLine(ax.c2p(0, f), ax.c2p(1, f), color=color, stroke_width=2, stroke_opacity=0.6)
        return VGroup(curve, fl)
    if name == "keep":
        a = args["upkeep"] + args["floor"] - args["n"] * args["saved"]

        def V(x):  # φ in [-2, 2] mapped to [0, 1]
            p = 4 * x - 2
            return 0.35 + 0.06 * (a * p**2 + p**4)

        curve = ax.plot(
            lambda x: float(np.clip(V(x), 0, 1)), x_range=[0, 1], color=color, stroke_width=4
        )
        pm = np.sqrt(-a / 2) if a < 0 else 0.0
        x = (pm + 2) / 4
        ball = Dot(ax.c2p(x, float(np.clip(V(x), 0, 1))) + UP * 0.09, radius=0.09, color=color)
        return VGroup(curve, ball)
    if name == "phase":
        c = ax.c2p(0.5, 0.5)
        ring = Circle(radius=0.8, color=color, stroke_width=2, stroke_opacity=0.5).move_to(c)
        phi = args["phi"]
        hand = Line(
            c,
            c + 0.8 * np.array([np.cos(phi + np.pi / 2), np.sin(phi + np.pi / 2), 0]),
            color=color,
            stroke_width=4,
        )
        tip = Dot(hand.get_end(), radius=0.08, color=color)
        return VGroup(ring, hand, tip)
    if name == "flip":
        h = args["pressure"] / 12
        # A is the wide bar, B the narrow one inside it: agreement is nesting
        w, op = (0.6, 0.55) if color == LEARNED else (0.26, 0.95)
        bar = Rectangle(width=w, height=max(h * CH, 0.01), stroke_width=0).set_fill(color, op)
        bar.move_to(ax.c2p(0.5, 0), aligned_edge=DOWN)
        th = Line(ax.c2p(0.2, args["theta"] / 12), ax.c2p(0.8, args["theta"] / 12), color=FLOOR)
        return VGroup(bar, th)
    raise ValueError(name)


class Duplex(Sonic, Scene):
    rate = 0.5
    max_turns = 40
    stuck_turns = 10  # how many turns to show when it never settles

    def construct(self):
        self.sonic_setup()
        a_view, b_view = start_views()
        a = Party("A", a_view, rate=self.rate)
        b = Party("B", b_view, rate=self.rate)
        start = {
            "A": {k: dict(v) for k, v in a_view.items()},
            "B": {k: dict(v) for k, v in b_view.items()},
        }
        turns = duplex(a, b, tol=0.01, max_turns=self.max_turns)
        grounded = len(turns) >= 2 and turns[-1].words == 0 and turns[-2].words == 0
        if not grounded:
            turns = turns[: self.stuck_turns]

        cap = caption(
            "Two parties who may only speak in theorems"
            if grounded
            else "Two parties who never learn"
        )
        self.play(FadeIn(cap))
        frames = VGroup(
            *[
                Rectangle(
                    width=CW + 0.3, height=CH + 0.3, color=DIM, stroke_width=1, stroke_opacity=0.4
                ).move_to(c)
                for c in CELLS.values()
            ]
        )
        names = VGroup(
            *[
                T(n, 16, DIM, font=MONO).next_to(frames[i], UP, buff=0.05).align_to(frames[i], LEFT)
                for i, n in enumerate(CELLS)
            ]
        )
        glyphs = {p: {n: glyph(n, start[p][n], COLORS[p]) for n in CELLS} for p in "AB"}
        self.play(
            FadeIn(frames), FadeIn(names), *[FadeIn(g) for p in "AB" for g in glyphs[p].values()]
        )

        col = {"A": LEFT * 5.9 + UP * 2.2, "B": RIGHT * 5.9 + UP * 2.2}
        heads = VGroup(
            T("A says", 18, LEARNED).move_to(col["A"]), T("B says", 18, SURPRISE).move_to(col["B"])
        )
        words = 0
        counter = T("words: 0", 18, CREATED).move_to(DOWN * 3.05 + RIGHT * 5.6)
        self.play(FadeIn(heads), FadeIn(counter))
        cur = {"views": start}

        def distance(name):
            spec = TERMS[name]
            va, vb = cur["views"]["A"][name], cur["views"]["B"][name]
            return max(abs(va[p.name] - vb[p.name]) / p.scale for p in spec.params)

        for n in CELLS:
            self.track(n, lambda n=n: distance(n))
        self.track("talking", lambda: 1.0 if cur.get("talking", True) else 0.0)
        stacks = {"A": VGroup(), "B": VGroup()}

        for turn in turns:
            p = turn.speaker
            lines = VGroup(
                *[T(line.replace(", ", ",\n  "), 13, COLORS[p], font=MONO) for line in turn.lines]
            )
            if not len(lines):
                lines = VGroup(T("…", 18, COLORS[p]))
            lines.arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(
                heads[0 if p == "A" else 1], DOWN, buff=0.2
            )
            if lines.width > 2.3:
                lines.scale_to_fit_width(2.3)
            words += turn.words
            for w in range(turn.words):
                self.event("word", after=0.05 + 0.06 * w, pan=-0.75 if p == "A" else 0.75)
            cur["views"] = turn.views
            new_counter = T(f"words: {words}", 18, CREATED).move_to(counter)
            anims = [
                FadeOut(stacks[p]),
                FadeIn(lines, shift=DOWN * 0.1),
                Transform(counter, new_counter),
            ]
            for q in "AB":
                for n in CELLS:
                    anims.append(Transform(glyphs[q][n], glyph(n, turn.views[q][n], COLORS[q])))
            self.play(*anims, run_time=1.1)
            stacks[p] = lines
            self.wait(0.25)

        cur["talking"] = False
        if grounded:
            tag = theorem_tag(
                ["grounded_equilibrium_needs_no_words"],
                "the conversation goes quiet; the picture stops changing",
            )
            self.play(FadeIn(tag))
            self.wait(2)
            # the words go, the agreement stays
            self.play(
                *[
                    FadeOut(m)
                    for m in (cap, heads, counter, stacks["A"], stacks["B"], tag, names, frames)
                ],
                run_time=2.5,
            )
            self.wait(4)
        else:
            tag = theorem_tag(
                ["stuck_equilibrium_costs_words_forever"],
                "nobody learns, so the same words come back each turn",
            )
            self.play(FadeIn(tag))
            self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])
        self.sonic_finish(self.score)

    @staticmethod
    def score(mix, curve, events):
        """Each term is a pair of voices, A left and B right. The interval
        between them is how far apart their views are; agreement is unison.
        Every word spoken is a blip on the speaker's side."""
        for i, n in enumerate(CELLS):
            d = np.clip(curve(n), 0, 1)
            base = float(semis(D4, [0, 4, 7, 12][i]))
            mix.tone(base, 0.11, pan=-0.7)
            mix.tone(base * 2 ** (d * 7 / 12), 0.11, pan=0.7, rough=d)
        mix.tone(D2, 0.12, harmonics=(1, 0.5, 0.25))
        for at, kind, kw in events:
            if kind == "word":
                mix.blip(at, D6, 0.22, pan=kw["pan"])

    @staticmethod
    def funk(mix, curve, events, song):
        """Verse: the conversation. Each term is a riff note played by both
        parties, A's clav on the left and B's on the right, as far apart in pitch
        as their views are. Every word is a hat. The riffs slide into unison and
        the hats stop: the groove is all that is left."""
        from funk import BAR, E4, clav, hat, semi

        ds = [np.clip(curve(n), 0, 1) for n in CELLS]
        for b in range(song.bars):
            i = min(int(b * BAR * 44100), mix.n - 1)
            song.drums(b, hat_g=0.5)
            song.bassline(b, 0.8)
            for k, st in enumerate((2, 6, 10, 14)):
                base = [0, 3, 7, 10][k]
                d = float(ds[k][i])
                song.hit(song.at(b, st), clav(semi(E4, base), 0.8), pan=-0.6)
                song.hit(song.at(b, st), clav(semi(E4, base + round(d * 6)), 0.8, rough=d), 0.6)
        for at, kind, kw in events:
            if kind == "word":
                song.hit(song.q(at), hat(0.8, open_=True, seed=int(at * 97)), pan=kw["pan"])


class DuplexStuck(Duplex):
    rate = 0.0
    max_turns = 10
    stuck_turns = 10
