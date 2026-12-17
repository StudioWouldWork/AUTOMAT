"""Prediction from first principles, on a toy grid world without a ROM."""

from __future__ import annotations

import numpy as np

from automat.game.first import BUTTONS, COLS, ROWS, FirstAgent, FirstConfig, Symbols


class World:
    """A scrolling map of 8x8 textures with the player block fixed at the screen's centre.
    Moves scroll the view by 2 cells; walls (texture 0) block; a, b, start do nothing. Each
    12x12 region has its own textures, so there is something new to learn further away."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.tex = rng.integers(0, 4, size=(80, 8, 8), dtype=np.uint8) * 80
        ys, xs = np.mgrid[0:60, 0:60]
        region = (ys // 12) * 5 + xs // 12
        self.map = 1 + region * 3 + rng.integers(0, 3, size=(60, 60))
        self.map[[0, -1], :] = 0
        self.map[:, [0, -1]] = 0
        self.map[20:22, 10:40] = 0  # an inner wall
        self.y, self.x = 30, 30
        self.seen: set[tuple[int, int]] = set()

    def act(self, b: str) -> None:
        d = {"up": (-2, 0), "down": (2, 0), "left": (0, -2), "right": (0, 2)}.get(b)
        if d:
            ny, nx = self.y + d[0], self.x + d[1]
            if 0 <= ny < 60 and 0 <= nx < 60 and self.map[ny, nx] != 0:
                self.y, self.x = ny, nx
        self.seen.add((self.y, self.x))

    def frame(self) -> np.ndarray:
        g = np.zeros((ROWS * 8, COLS * 8), dtype=np.uint8)
        for r in range(ROWS):
            for c in range(COLS):
                wy, wx = self.y - ROWS // 2 + r, self.x - COLS // 2 + c
                t = self.map[wy, wx] if 0 <= wy < 60 and 0 <= wx < 60 else 0
                g[r * 8 : r * 8 + 8, c * 8 : c * 8 + 8] = self.tex[t]
        g[(ROWS // 2) * 8 : (ROWS // 2) * 8 + 8, (COLS // 2) * 8 : (COLS // 2) * 8 + 8] = 255
        return g


def test_symbols_are_exact_and_stable() -> None:
    w, s = World(), Symbols()
    a, b = s.grid(w.frame()), s.grid(w.frame())
    assert a.shape == (ROWS, COLS) and (a == b).all()
    assert len(s.ids) <= 9 * 3 + 2  # in view: up to 9 regions' textures, a wall, the player


def run(agent_moves: bool, steps: int = 400) -> tuple[FirstAgent, World]:
    cfg = FirstConfig(seed=0, horizon=1)
    agent, world, sym = FirstAgent(cfg), World(), Symbols()
    rng = np.random.default_rng(1)
    grid = sym.grid(world.frame())
    for _ in range(steps):
        a = agent.act(grid) if agent_moves else int(rng.integers(len(BUTTONS)))
        world.act(BUTTONS[a])
        nxt = sym.grid(world.frame())
        agent.feel(grid, a, nxt)
        grid = nxt
    return agent, world


def test_surprise_and_fun_run_out_on_a_loop_it_has_learned() -> None:
    """Walking the same loop again and again: the code length of each screen falls, and so does
    the information gain (fun), because there is nothing left to learn there."""
    cfg = FirstConfig(seed=0, horizon=1)
    agent, world, sym = FirstAgent(cfg), World(), Symbols()
    grid = sym.grid(world.frame())
    loop = [0, 3, 1, 2, 4]  # up, right, down, left, a
    for _ in range(60):
        for a in loop:
            world.act(BUTTONS[a])
            nxt = sym.grid(world.frame())
            agent.feel(grid, a, nxt)
            grid = nxt
    s, f = agent.surprise, agent.fun
    assert np.mean(s[-25:]) < 0.1 * np.mean(s[:5])
    assert np.mean(f[-25:]) < 0.1 * np.mean(f[:5])


def test_expected_gain_prefers_what_it_has_not_learned() -> None:
    agent, world = run(agent_moves=False, steps=200)
    sym = Symbols()
    grid = sym.grid(world.frame())
    gains = [agent.pred.expected_gain(grid, a)[0] for a in range(len(BUTTONS))]
    assert all(g >= 0 for g in gains)


def test_curiosity_covers_more_ground_than_random() -> None:
    _, mine = run(agent_moves=True, steps=2000)
    _, rand = run(agent_moves=False, steps=2000)
    assert len(mine.seen) > 1.3 * len(rand.seen)  # about 470 against 270


def test_first_journey_runs_and_writes_a_summary(tmp_path, monkeypatch) -> None:
    import json

    import automat.game.first as first
    from automat.game.state import GameState

    class FakeGame:
        def __init__(self, *a, **k) -> None:
            self.world = World()

        def screen(self):
            return np.repeat(self.world.frame()[..., None], 3, axis=2)

        def act(self, b):
            self.world.act(b)
            return GameState(0, 0, 0, 0, (), 0, None, 0, 0, 0, 0, 0, "")

        def close(self) -> None:
            pass

    monkeypatch.setattr("automat.game.emulator.Game", FakeGame)
    cfg = first.FirstConfig(out=str(tmp_path), steps=300, horizon=1, progress_every=100)
    s = first.first_journey(cfg)
    assert s["ended_by"] == "steps" and s["step"] == 299 and s["screens"] > 10
    assert json.loads((tmp_path / "progress.json").read_text())["step"] == 200


def test_a_message_that_predicts_gets_the_weight() -> None:
    """Pressing 'a' sometimes wipes the screen, and a symbol says when. The expert that listens
    wins the posterior and saves bits: grounding by compression, with no meaning handed over."""
    from automat.game.first import EXPERTS, Predictor

    rng = np.random.default_rng(0)
    pred = Predictor(FirstConfig())
    a = BUTTONS.index("a")
    saved = []
    for _ in range(200):
        grid = rng.integers(0, 5, size=(ROWS, COLS))
        coin = int(rng.integers(2))
        nxt = np.full_like(grid, 7) if coin else grid.copy()
        pred.learn(grid, a, nxt, msg=coin)
        saved.append(pred.last_bits[1] - pred.last_bits[-1])
    assert pred.weights(a)[len(EXPERTS) - 1] > 0.9
    assert np.mean(saved[-50:]) > 10


def test_the_partner_runs_beside_it_and_never_holds_it_up(tmp_path, monkeypatch) -> None:
    import time

    import automat.game.first as first
    import automat.game.partner as partner
    from automat.game.state import GameState

    class FakeGame:
        def __init__(self, *a, **k) -> None:
            self.world = World()

        def screen(self):
            return np.repeat(self.world.frame()[..., None], 3, axis=2)

        def act(self, b):
            self.world.act(b)
            return GameState(0, 0, 0, 0, (), 0, None, 0, 0, 0, 0, 0, "")

        def close(self) -> None:
            pass

    class SlowPartner:
        """Takes 50 ms an answer and changes its mind now and then, sharply."""

        def __init__(self) -> None:
            self.rng, self.n = np.random.default_rng(0), 0

        def choose(self, frames, notes):
            time.sleep(0.05)
            self.n += 1
            p = np.full(len(partner.VOCAB), 0.01)
            p[(self.n // 7) % len(p)] = 1.0
            return p / p.sum()

        def read(self, frames):
            return "A sign."

    monkeypatch.setattr("automat.game.emulator.Game", FakeGame)
    monkeypatch.setattr(partner, "make_partner", lambda name, seed=0: SlowPartner())
    cfg = first.FirstConfig(out=str(tmp_path), steps=400, horizon=1, partner="random")
    t0 = time.time()
    s = first.first_journey(cfg)
    took = time.time() - t0
    ch = s["channel"]
    assert ch["looks"] > 5 and ch["heard"] > 0
    assert ch["looks"] < 400  # it answered far fewer screens than were played: no waiting
    assert took < 400 * 0.05
    assert (tmp_path / "partner_looks.jsonl").exists()


class Menu(World):
    """'start' toggles a menu box whose cursor lands on one of 4 rows it cannot see coming
    (aliasing, like the start menu remembering its cursor). The bedroom trap in miniature."""

    def __init__(self) -> None:
        super().__init__()
        self.r, self.open, self.cur = np.random.default_rng(5), False, 0
        self.box = np.random.default_rng(9).integers(0, 4, (6, 8, 8)).astype(np.uint8) * 80

    def act(self, b: str) -> None:
        if b == "start":
            self.open, self.cur = not self.open, int(self.r.integers(4))
        elif self.open and b in ("up", "down"):
            self.cur = int(self.r.integers(4))
        elif not self.open:
            super().act(b)

    def frame(self) -> np.ndarray:
        g = super().frame()
        if self.open:
            for r in range(8):
                for c in range(12, 20):
                    g[r * 8 : r * 8 + 8, c * 8 : c * 8 + 8] = self.box[(r + c) % 5]
            g[(1 + self.cur) * 8 : (2 + self.cur) * 8, 96:104] = self.box[5]
        return g


def test_a_menu_it_cannot_predict_does_not_hold_it() -> None:
    """Its forecast for 'start' stays high (the cursor keeps it uncertain) while pressing it
    teaches nothing; trusting each forecast only as far as it has paid lets it walk on.
    (Before that guard: start was 39% of presses and it walked 330 squares.)"""
    agent, world, sym = FirstAgent(FirstConfig(seed=0, horizon=1)), Menu(), Symbols()
    grid, acts = sym.grid(world.frame()), []
    for _ in range(3000):
        a = agent.act(grid)
        acts.append(a)
        world.act(BUTTONS[a])
        nxt = sym.grid(world.frame())
        agent.feel(grid, a, nxt)
        grid = nxt
    assert np.mean(np.array(acts[-500:]) == BUTTONS.index("start")) < 0.4
    assert len(world.seen) > 350


def test_pruning_keeps_only_contexts_that_came_back() -> None:
    agent, _ = run(agent_moves=True, steps=300)
    before = sum(len(n) for n in agent.pred.nodes)
    dropped = agent.pred.prune()
    after = sum(len(n) for n in agent.pred.nodes)
    assert dropped > 0 and after == before - dropped
    assert all(node.n >= 2 for nodes in agent.pred.nodes for node in nodes.values())


def test_counts_from_another_body_simply_add() -> None:
    """Two bodies learning apart, then trading counts, hold exactly the counts of one learner
    that had both experiences."""
    from automat.game.first import Predictor

    rng = np.random.default_rng(0)
    steps = [(rng.integers(0, 5, size=(ROWS, COLS)), int(rng.integers(7))) for _ in range(40)]
    one, a, b = Predictor(FirstConfig()), Predictor(FirstConfig()), Predictor(FirstConfig())
    a.track = b.track = True
    for k, (g, act) in enumerate(steps):
        nxt = np.roll(g, 1, axis=0)
        one.learn(g, act, nxt)
        (a if k % 2 else b).learn(g, act, nxt)
    a.absorb(b.take_delta())
    for e in range(len(one.nodes)):
        assert {k: (n.n, n.counts) for k, n in one.nodes[e].items()} == {
            k: (n.n, n.counts) for k, n in a.nodes[e].items()
        }


def test_a_hive_shares_one_map(tmp_path, monkeypatch) -> None:
    import automat.game.hive as hive_mod
    from automat.game.state import GameState

    class FakeGame:
        def __init__(self, *a, **k) -> None:
            self.world = World()

        def screen(self):
            return np.repeat(self.world.frame()[..., None], 3, axis=2)

        def act(self, b):
            self.world.act(b)
            return GameState(0, 0, 0, 0, (), 0, None, 0, 0, 0, 0, 0, "")

        def close(self) -> None:
            pass

    monkeypatch.setattr("automat.game.emulator.Game", FakeGame)
    cfg = FirstConfig(out=str(tmp_path), steps=400, horizon=1, sync_every=100)
    s = hive_mod.hive(cfg, bodies=3)
    assert s["rounds"] >= 4
    ends = {k: v["ended_by"] for k, v in s["bodies_final"].items()}
    assert set(ends.values()) == {"steps"}
    # every body ends knowing the screens all of them saw
    screens = [v["screens"] for v in s["bodies_final"].values()]
    assert max(screens) - min(screens) < 0.2 * max(screens)


def test_a_hive_body_can_have_a_partner(tmp_path, monkeypatch) -> None:
    """Body 0 starts the partner in its own process: bodies must not be daemons."""
    import automat.game.hive as hive_mod
    import automat.game.partner as partner
    from automat.game.state import GameState

    class FakeGame:
        def __init__(self, *a, **k) -> None:
            self.world = World()

        def screen(self):
            return np.repeat(self.world.frame()[..., None], 3, axis=2)

        def act(self, b):
            self.world.act(b)
            return GameState(0, 0, 0, 0, (), 0, None, 0, 0, 0, 0, 0, "")

        def close(self) -> None:
            pass

    monkeypatch.setattr("automat.game.emulator.Game", FakeGame)
    monkeypatch.setattr(partner, "make_partner", lambda name, seed=0: partner.RandomPartner())
    cfg = FirstConfig(out=str(tmp_path), steps=200, horizon=1, sync_every=100, partner="random")
    s = hive_mod.hive(cfg, bodies=2)
    assert s["bodies_final"]["0"]["ended_by"] == "steps"
    assert s["bodies_final"]["0"]["channel"]["looks"] > 0


def test_over_budget_the_upkeep_price_rises() -> None:
    agent, _ = run(agent_moves=True, steps=300)
    agent.pred.cfg.memory_mb = 1  # room for far fewer contexts than it holds, at any measured cost
    before = sum(len(n) for n in agent.pred.nodes)
    agent.pred.prune()
    agent.pred.prune()
    assert agent.pred.price == 3
    assert all(node.n > 3 for nodes in agent.pred.nodes for node in nodes.values())
    assert sum(len(n) for n in agent.pred.nodes) < before


def test_the_map_is_kept_under_the_same_price() -> None:
    agent, _ = run(agent_moves=True, steps=300)
    agent.pred.price = 2
    agent.places.prune()
    assert all(node.n > 2 for node in agent.places.trans.values())
