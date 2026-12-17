"""The deep end on a toy screen: it learns, predicts its own surprise, and talks."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from automat.game.deep import BUTTONS, DeepAgent, DeepConfig  # noqa: E402


class Strip:
    """A bright bar that left/right move; other presses do nothing."""

    def __init__(self) -> None:
        self.x = 40

    def frame(self) -> np.ndarray:
        f = np.zeros((144, 160, 3), np.uint8)
        f[60:84, self.x : self.x + 16] = 255
        return f

    def act(self, b: str) -> None:
        self.x = int(np.clip(self.x + 8 * (b == "right") - 8 * (b == "left"), 0, 144))


def test_deep_agent_learns_and_knows_its_own_surprise():
    cfg = DeepConfig(
        device="cpu", buffer=2000, batch=32, flip_at=50, stuck_long=200, channel="words"
    )
    agent, world = DeepAgent(cfg), Strip()
    frame = world.frame()
    for _ in range(3000):
        b = agent.act(frame)
        world.act(b)
        frame = world.frame()
        agent.feel(frame)
    s = agent.surprise
    assert np.mean(s[-500:]) < np.mean(s[:300])  # its world model learned
    assert len(agent.self_err) > 0
    agent.hear(2, {"word": "left"}, confidence=0.5)
    assert agent.act(frame) in BUTTONS and agent.mode == "listen"


def test_a_neural_message_that_predicts_gets_used():
    """The bar's next move is told by a message: +1 vector before right-ish futures. With the
    message fed into its predictor, AUTOMAT's error is lower with it than without it."""
    cfg = DeepConfig(device="cpu", buffer=3000, batch=32, epsilon=1.0, listen_window=1)
    agent, world = DeepAgent(cfg), Strip()
    up = np.zeros(cfg.msg_dim, np.float32)
    up[0] = 1.0
    frame = world.frame()
    for _ in range(3000):
        b = agent.act(frame)
        # the partner knows which way the bar will move and says so before the press lands
        world.act(b)
        if b in ("left", "right"):
            v = up if b == "right" else -up
            agent.hear_vec(v, {}, confidence=0.0)  # held for 5 steps at least
        frame = world.frame()
        agent.feel(frame)
    gains = [g for t, g in agent.msg_gain if t > 2000]
    assert gains and float(np.mean(gains)) > 0.0


def test_top_periods_finds_a_rhythm():
    from automat.game.deep import top_periods

    t = np.arange(4000)
    per = top_periods(list(np.sin(2 * np.pi * t / 50)), k=1)
    assert abs(per[0][0] - 50) < 2


def test_top_periods_on_a_short_series():
    from automat.game.deep import top_periods

    assert top_periods(list(np.random.default_rng(0).random(67)), k=2)


def test_drive_mode_runs_with_a_partner_hand(tmp_path, monkeypatch):
    """The drive loop without a ROM: a fake game, the random partner as the pretrained hand."""
    import automat.game.deep as deep
    from automat.game.state import GameState

    class FakeGame:
        def __init__(self, *a, **k) -> None:
            self.world = Strip()

        def screen(self):
            return self.world.frame()

        def act(self, b):
            self.world.act(b)
            return GameState(0, 0, 0, 0, (), 0, None, 0, 0, 0, 0, 0, "")

        def close(self) -> None:
            pass

    monkeypatch.setattr("automat.game.emulator.Game", FakeGame)
    cfg = deep.DeepConfig(
        out=str(tmp_path), steps=600, device="cpu", buffer=1000, batch=16,
        partner="random", mode="drive", drive_every=3, flip_at=50, stuck_long=100,
    )  # fmt: skip
    s = deep.deep_journey(cfg)
    assert s["drive"]["steps_driven"] >= 200
    assert s["drive"]["fun_after_own"] is not None
    assert s["memory"]["replay"] == "plain" and s["memory"]["forgotten"] == 0

    cfg.replay, cfg.buffer, cfg.out = "surprise", 200, str(tmp_path / "surprise")
    s = deep.deep_journey(cfg)
    assert s["memory"]["forgotten"] >= 300  # full after 200 steps, then one forgotten a step
    assert s["memory"]["kept_age_median_steps"] is not None
    assert s["ended_by"] == "steps" and s["badges"] == {}
