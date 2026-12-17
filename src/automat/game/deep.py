"""The deep end: raw pixels in, raw presses out, nothing handed over.

AUTOMAT here is one learner and nothing else. No pretrained eyes, no place map, no screen reader,
no slots, no sprite blanking, no planner, no RAM. Its eyes start from random weights and learn as
it plays. The RAM is read only to score the run afterwards and is never shown to it.

- World model (JEPA-style, learned online): an encoder E (random init), a target encoder (an
  exponential moving average of E, so the targets drift slowly), and a predictor P(E(x_t), a)
  of the target latent of x_{t+1}. A variance term keeps the latents from collapsing. Surprise
  is the prediction error on each step.
- Self-model (a strange loop, GEB): S(E(x), a) predicts its own surprise for each press, and a
  slow copy S_slow lags behind it. S_slow - S is how much its surprise there has been falling:
  expected learning progress. It presses where it expects to learn most (softmax), not where it
  expects most surprise, so a noisy wall stops paying once nothing more is learned there.
- Fun: realized learning progress, a slow average of its surprise minus a fast one.

The symmetric filter, the same on both sides of the channel to the partner (partner.py): each
speaks only from its own surprise against its own usual. AUTOMAT cries when its fun has stayed
below half its long-run level for `flip_at` steps, and sends news when its surprise is more than
`news_z` sd above usual. The partner speaks on its own news and answers only when it is sure.
A heard symbol is a bare id; what it means is learned from the fun that follows pressing after it.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.maps import map_name
from automat.game.state import BADGES as BADGE_NAMES

HALL_OF_FAME = 0x76  # pret/pokered map_constants.asm: entered when the game is beaten

BUTTONS = ("up", "down", "left", "right", "a", "b", "start")


@dataclass
class DeepConfig:
    rom: str = "roms/pokemon_red.gb"
    out: str = "runs/deep"
    steps: int = 100000
    seed: int = 0
    goal_map: int = 1
    device: str = "auto"
    latent: int = 128
    lr: float = 3e-4
    batch: int = 64
    buffer: int = 20000
    train_every: int = 4
    ema: float = 0.99  # target encoder
    slow: float = 0.995  # the self-model's slow copy
    temperature: float = 0.5
    epsilon: float = 0.05
    fun_fast: int = 50
    fun_slow: int = 500
    flip_at: int = 300
    stuck_frac: float = 0.5
    stuck_long: int = 5000
    news_z: float = 3.0
    news_gap: int = 200
    listen_window: int = 50
    partner: str = ""  # random, minicpm
    partner_every: int = 50
    partner_news_z: float = 3.0
    partner_conf_at: float = 0.2
    # "neural": the partner sends a vector (its own state), which AUTOMAT feeds into its
    # prediction of the next screen and of its own surprise; a message means whatever it helps
    # predict. "words": a bare symbol id that steers presses (the earlier channel).
    channel: str = "neural"
    # "drive": the pretrained model plays. The ground filter decides when: it presses every
    # `drive_every` steps, and every step while AUTOMAT is stuck (a cry) until its fun comes
    # back or `listen_window` steps pass; AUTOMAT's own curiosity presses the rest. The filter
    # also decides what it remembers: at each news (a surprise spike) the screen's text is kept
    # as a note in its prompt, the last `drive_memory` of them.
    mode: str = "talk"
    drive_every: int = 4
    drive_memory: int = 8
    # "surprise": the rule on AUTOMAT's own memory. A step is kept and replayed in proportion
    # to what it is still teaching: how far its error fell the last time it was replayed
    # (learning progress, the theory's fun, not raw surprise, so noise that never gets
    # predicted fades). A new step starts at the top, so each is replayed at least once. When
    # memory is full the dullest of a few random steps is forgotten, not the oldest.
    # "plain": first in, first out, replayed uniformly.
    replay: str = "plain"
    # When a run ends (scored from RAM, never shown to AUTOMAT). "map": on entering goal_map.
    # "gym": only on a badge or on the Hall of Fame (the game finished); steps 0 means no cap.
    until: str = "map"
    replay_alpha: float = 1.0
    forget_pool: int = 32
    msg_dim: int = 64


class RunningZ:
    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha, self.m, self.v, self.n = alpha, 0.0, 1.0, 0

    def z(self, x: float) -> float:
        if self.n == 0:
            self.m, self.v, self.n = x, max(x * x, 1e-6), 1
            return 0.0
        z = (x - self.m) / np.sqrt(self.v + 1e-12)
        d = x - self.m
        self.m += self.alpha * d
        self.v += self.alpha * (d * d - self.v)
        self.n += 1
        return float(z)


class DeepAgent:
    def __init__(self, cfg: DeepConfig) -> None:
        import copy

        import torch  # pyright: ignore[reportMissingImports]
        from torch import nn  # pyright: ignore[reportMissingImports]

        self.cfg, self.torch = cfg, torch
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        dev = (
            cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dev = dev
        n_a, lat = len(BUTTONS), cfg.latent
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(), nn.Conv2d(128, 128, 3, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(128 * 5 * 5, lat),
        ).to(dev)  # fmt: skip
        self.target = copy.deepcopy(self.enc).requires_grad_(False)
        self.act_emb = nn.Embedding(n_a, 32).to(dev)
        self.msg_in = nn.Linear(cfg.msg_dim, 32).to(dev)  # its own reading of a message
        self.pred = nn.Sequential(
            nn.Linear(lat + 64, 512), nn.GELU(), nn.Linear(512, lat)
        ).to(dev)  # fmt: skip
        self.selfm = nn.Sequential(
            nn.Linear(lat + 32, 256), nn.GELU(), nn.Linear(256, n_a)
        ).to(dev)  # fmt: skip
        self.selfm_slow = copy.deepcopy(self.selfm).requires_grad_(False)
        params = [
            *self.enc.parameters(),
            *self.act_emb.parameters(),
            *self.msg_in.parameters(),
            *self.pred.parameters(),
            *self.selfm.parameters(),
        ]
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01)
        shape = (cfg.buffer, 72, 80)
        self.buf_x = torch.zeros(shape, dtype=torch.uint8, device=dev)
        self.buf_y = torch.zeros_like(self.buf_x)
        self.buf_a = torch.zeros(cfg.buffer, dtype=torch.long, device=dev)
        self.buf_m = torch.zeros(cfg.buffer, cfg.msg_dim, dtype=torch.float16, device=dev)
        self.buf_p = torch.zeros(cfg.buffer, device=dev)  # what each kept step is still teaching
        self.buf_e = torch.zeros(cfg.buffer, device=dev)  # its error when last seen
        self.forgot_age: list[int] = []  # under "surprise": how long forgotten steps were kept
        self.buf_t = torch.zeros(cfg.buffer, dtype=torch.long, device=dev)
        self.msg = torch.zeros(cfg.msg_dim, device=dev)  # what it is hearing now (zero: nothing)
        self._msg_left = 0
        self.msg_gain: list[tuple[int, float]] = []  # (step, error without it - error with it)
        self.size = 0
        self.ptr = 0
        self.step = 0
        self._x: Any = None
        self._a = 0
        self.e_fast = self.e_slow = None
        self.fun = 0.0
        self.fun_smooth = 0.0
        self.fun_long = 0.0
        self.fun_trace: list[float] = []
        self.pressure = 0.0
        self.crying = self.news = False
        self._news_at = -(10**9)
        self.ez = RunningZ()
        self.heard: int | None = None
        self._heard_left = 0
        self.sym_q: dict[tuple[int, int], float] = {}
        self.sym_n: dict[tuple[int, int], int] = {}
        self.msg_log: list[dict[str, Any]] = []
        self.msg_counts: dict[str, int] = {}
        self.surprise: list[float] = []
        self.self_err: deque[float] = deque(maxlen=2000)
        self.mode = ""

    # -- seeing ----------------------------------------------------------------------------------

    def _tensor(self, frame: np.ndarray) -> Any:
        g = frame.mean(axis=2) if frame.ndim == 3 else frame
        small = g.reshape(72, 2, 80, 2).mean(axis=(1, 3)).astype(np.uint8)
        return self.torch.from_numpy(small).to(self.dev)

    def _z(self, x: Any, net: Any = None) -> Any:
        net = net or self.enc
        z = net(x.float().unsqueeze(1) / 255.0)
        # Layer norm fixes the scale, so an error of 0.1 means the same late as early.
        return self.torch.nn.functional.layer_norm(z, (self.cfg.latent,))

    # -- acting ----------------------------------------------------------------------------------

    def take(self, frame: np.ndarray, button: str) -> None:
        """Another hand pressed this button: it still learns from what follows."""
        self._x = self._tensor(frame)
        self._a = BUTTONS.index(button) if button in BUTTONS else 0
        self.mode = "driven"

    def act(self, frame: np.ndarray) -> str:
        torch = self.torch
        self._x = self._tensor(frame)
        if self.cfg.channel == "words" and self.heard is not None and self._heard_left > 0:
            a = self._listen()
            self.mode = "listen"
        else:
            with torch.no_grad():
                z = self._z(self._x[None])
                zm = torch.cat([z, self.msg_in(self.msg[None])], dim=1)
                lp = (self.selfm_slow(zm) - self.selfm(zm))[0].float().cpu().numpy()
            if self.rng.random() < self.cfg.epsilon:
                a = int(self.rng.integers(len(BUTTONS)))
            else:
                h = (lp - lp.mean()) / (lp.std() + 1e-8)
                p = np.exp((h - h.max()) / max(self.cfg.temperature, 1e-6))
                a = int(self.rng.choice(len(BUTTONS), p=p / p.sum()))
            self.mode = "curious"
        self._a = a
        return BUTTONS[a]

    def _listen(self) -> int:
        sym = self.heard
        assert sym is not None
        total = sum(self.sym_n.get((sym, a), 0) for a in range(len(BUTTONS)))

        def worth(a: int) -> float:
            n = self.sym_n.get((sym, a), 0)
            if n == 0:
                return float("inf")
            return self.sym_q.get((sym, a), 0.0) + float(np.sqrt(2 * np.log(total + 1) / n))

        ws = [worth(a) for a in range(len(BUTTONS))]
        best = max(ws)
        picks = [a for a, w in enumerate(ws) if w == best]
        return picks[int(self.rng.integers(len(picks)))]

    # -- learning --------------------------------------------------------------------------------

    def feel(self, frame: np.ndarray) -> float:
        torch, cfg = self.torch, self.cfg
        y = self._tensor(frame)
        a = torch.tensor([self._a], device=self.dev)
        m = self.msg[None]
        with torch.no_grad():
            z = self._z(self._x[None])
            mi = self.msg_in(m)
            zp = self.pred(torch.cat([z, self.act_emb(a), mi], dim=1))
            zt = self._z(y[None], self.target)
            e = float(((zp - zt) ** 2).mean())
            guess = float(self.selfm(torch.cat([z, mi], dim=1))[0, self._a])
            if self._msg_left > 0:  # what the message is worth: the same step without it
                z0 = self.pred(torch.cat([z, self.act_emb(a), self.msg_in(m * 0)], dim=1))
                self.msg_gain.append((self.step, float(((z0 - zt) ** 2).mean()) - e))
        self.self_err.append(abs(guess - e))
        if cfg.replay == "surprise" and self.size >= cfg.buffer:
            pool = torch.randint(0, cfg.buffer, (cfg.forget_pool,), device=self.dev)
            self.ptr = int(pool[int(torch.argmin(self.buf_p[pool]))])
            if len(self.forgot_age) < 100000:
                self.forgot_age.append(self.step - int(self.buf_t[self.ptr]))
        self.buf_x[self.ptr], self.buf_y[self.ptr], self.buf_a[self.ptr] = self._x, y, self._a
        self.buf_m[self.ptr] = self.msg.half()
        top = float(self.buf_p[: self.size].max()) if self.size else e
        self.buf_p[self.ptr], self.buf_e[self.ptr], self.buf_t[self.ptr] = max(top, e), e, self.step
        if self._msg_left > 0:
            self._msg_left -= 1
            if self._msg_left == 0:
                self.msg.zero_()
        if self.size < cfg.buffer or cfg.replay != "surprise":
            self.ptr = (self.ptr + 1) % cfg.buffer
        self.size = min(self.size + 1, cfg.buffer)
        self.step += 1
        if self.step % cfg.train_every == 0 and self.size >= cfg.batch:
            self._train()
        self.surprise.append(e)
        self._fun(e)
        self._speak(e)
        if self.heard is not None:
            key = (self.heard, self._a)
            n = self.sym_n.get(key, 0) + 1
            q = self.sym_q.get(key, 0.0)
            self.sym_q[key] = q + (self.fun - q) / n
            self.sym_n[key] = n
            self._heard_left -= 1
            if self._heard_left <= 0:
                self.heard = None
        return e

    def _train(self) -> None:
        torch, cfg = self.torch, self.cfg
        if cfg.replay == "surprise":
            w = (self.buf_p[: self.size] + 1e-6) ** cfg.replay_alpha
            idx = torch.multinomial(w, cfg.batch, replacement=True)
        else:
            idx = torch.randint(0, self.size, (cfg.batch,), device=self.dev)
        x, y, a = self.buf_x[idx], self.buf_y[idx], self.buf_a[idx]
        mi = self.msg_in(self.buf_m[idx].float())
        z = self._z(x)
        zp = self.pred(torch.cat([z, self.act_emb(a), mi], dim=1))
        with torch.no_grad():
            zt = self._z(y, self.target)
        err = ((zp - zt) ** 2).mean(dim=1)
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = torch.relu(1.0 - std).mean()  # keep the latents from collapsing
        guess = self.selfm(torch.cat([z.detach(), mi], dim=1)).gather(1, a[:, None])[:, 0]
        self_loss = ((guess - err.detach()) ** 2).mean()
        loss = err.mean() + var_loss + self_loss
        if cfg.replay == "surprise":  # learning progress: how far its error fell since last time
            new = err.detach()
            self.buf_p[idx] = torch.relu(self.buf_e[idx] - new)
            self.buf_e[idx] = new
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for t, s in zip(self.target.parameters(), self.enc.parameters(), strict=True):
                t.mul_(cfg.ema).add_(s, alpha=1 - cfg.ema)
            for t, s in zip(self.selfm_slow.parameters(), self.selfm.parameters(), strict=True):
                t.mul_(cfg.slow).add_(s, alpha=1 - cfg.slow)

    def _fun(self, e: float) -> None:
        cfg = self.cfg
        if self.e_fast is None or self.e_slow is None:
            self.e_fast = self.e_slow = e
        self.e_fast += (e - self.e_fast) / cfg.fun_fast
        self.e_slow += (e - self.e_slow) / cfg.fun_slow
        self.fun = max(0.0, self.e_slow - self.e_fast)  # surprise falling: learning
        self.fun_smooth += (self.fun - self.fun_smooth) / cfg.fun_fast
        self.fun_long += (self.fun_smooth - self.fun_long) / cfg.stuck_long
        self.fun_trace.append(self.fun)

    def _say(self, way: str, kind: str, what: dict[str, Any]) -> None:
        self.msg_counts[f"{way}:{kind}"] = self.msg_counts.get(f"{way}:{kind}", 0) + 1
        if len(self.msg_log) < 50000:
            last = self.surprise[-1] if self.surprise else None
            self.msg_log.append(
                {"step": self.step, "way": way, "kind": kind, **what, "automat_err": last,
                 "automat_fun": round(self.fun_smooth, 6)}
            )  # fmt: skip

    def _speak(self, e: float) -> None:
        cfg = self.cfg
        flat = self.fun_smooth < cfg.stuck_frac * self.fun_long
        self.pressure = self.pressure + 1 if flat else 0.0
        if self.pressure >= cfg.flip_at:
            self.pressure, self.crying = 0.0, True
            self._say("up", "cry", {})
        z = self.ez.z(e)
        if (
            z > cfg.news_z
            and not self.crying
            and self.heard is None
            and self.step - self._news_at > cfg.news_gap
        ):
            self.news, self._news_at = True, self.step
            self._say("up", "news", {"z": round(z, 2)})

    def hear(self, symbol: int, said: dict[str, Any], confidence: float) -> None:
        self.crying = self.news = False
        window = max(5, round(self.cfg.listen_window * min(max(confidence, 0.0), 1.0)))
        self.heard, self._heard_left = symbol, window
        self._say("down", "symbol", {"symbol": symbol, "listen": window, **said})

    def hear_vec(self, vec: np.ndarray, said: dict[str, Any], confidence: float) -> None:
        """A neural message: held in mind for a while (longer if the sender was sure) and fed
        into its predictions. It means whatever it helps predict."""
        self.crying = self.news = False
        window = max(5, round(self.cfg.listen_window * min(max(confidence, 0.0), 1.0)))
        self.msg = self.torch.tensor(vec, dtype=self.torch.float32, device=self.dev)
        self._msg_left = window
        self._say("down", "vector", {"listen": window, **said})

    def no_answer(self, said: dict[str, Any]) -> None:
        self.crying = self.news = False
        self._say("down", "pass", said)


def top_periods(xs: list[float], k: int = 5) -> list[list[float]]:
    """The strongest rhythms in a series (FFT of the detrended signal): [period in steps,
    share of power], strongest first. Does surprise come in waves, and at what lengths?"""
    x = np.asarray(xs, dtype=float)
    if len(x) < 64:
        return []
    w = min(201, len(x) // 2 * 2 - 1)  # an odd kernel no longer than the series
    x = x - np.convolve(x, np.ones(w) / w, mode="same")  # take out the slow trend
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x))
    p[0] = 0.0
    top = np.argsort(p)[::-1][:k]
    total = p.sum() + 1e-12
    return [[round(float(1.0 / f[i]), 1), round(float(p[i] / total), 4)] for i in top if f[i] > 0]


def _mean_after(fun: list[float], who: list[bool], mine: bool) -> float | None:
    xs = [f for f, w in zip(fun, who, strict=False) if w == mine]
    return round(float(np.mean(xs)), 7) if xs else None


def _blocks(xs: list[float], n: int) -> list[float]:
    return [round(float(np.mean(xs[i : i + n])), 5) for i in range(0, len(xs), n)]


def _median(xs: list[int]) -> float | None:
    return float(np.median(xs)) if xs else None


def deep_journey(cfg: DeepConfig) -> dict[str, Any]:
    """One run in the deep end, from power-on. RAM is read only for the score."""
    from automat.game.emulator import Game
    from automat.game.partner import Channel, make_partner
    from automat.game.record import IntroLatch

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    game = Game(cfg.rom, fresh=True)
    intro = IntroLatch()  # for the score: the game counts once the player walks (journey.py)
    intro_done = None
    agent = DeepAgent(cfg)
    partner = make_partner(cfg.partner, cfg.seed) if cfg.partner else None
    channel = Channel(cfg.seed)
    pz = RunningZ(alpha=0.05)
    screens: deque[np.ndarray] = deque(maxlen=4)
    looks: list[dict[str, Any]] = []
    p_secs = 0.0
    notes: list[str] = []
    drive_left = 0
    drove = 0
    who: list[bool] = []  # per step: did the pretrained model press?
    first: dict[int, int] = {}
    tiles: set[tuple[int, int, int]] = set()
    reached = None
    t0 = time.time()
    frame = game.screen()
    ended_by = "steps"
    badges_at: dict[str, int] = {}
    i = -1
    while cfg.steps <= 0 or i + 1 < cfg.steps:
        i += 1
        screens.append(frame)
        if (
            cfg.mode == "talk"
            and partner is not None
            and (agent.crying or agent.news or i % cfg.partner_every == 0)
        ):
            look = partner.look(list(screens))
            p_secs += look.seconds
            z = pz.z(look.kl) if look.kl is not None else 0.0
            why = "cry" if agent.crying else "news" if agent.news else "its_news"
            info = {
                "why": why,
                "partner_kl": None if look.kl is None else round(look.kl, 4),
                "partner_kl_z": round(z, 2),
                "partner_conf": round(look.confidence, 3),
                "partner_wants": round(look.wants, 3),
            }
            looks.append(
                {"step": i, **info, "automat_err": agent.surprise[-1] if agent.surprise else None}
            )
            asked = agent.crying or agent.news
            if look.confidence >= cfg.partner_conf_at and (asked or z > cfg.partner_news_z):
                t1 = time.time()
                said = partner.answer(list(screens), cry=agent.crying, look=look)
                p_secs += time.time() - t1
                what = {"word": said.word, **info, **said.extra}
                if cfg.channel == "neural" and look.vec is not None:
                    agent.hear_vec(look.vec, what, look.confidence)
                else:
                    agent.hear(channel.symbol[said.word], what, look.confidence)
            elif asked:
                agent.no_answer(info)
        if cfg.mode == "drive" and partner is not None:
            if agent.news:
                t1 = time.time()
                note = partner.read(list(screens)).strip()
                p_secs += time.time() - t1
                if note and note.lower().rstrip(".") != "none":
                    notes.append(note[:160])
                    del notes[: -cfg.drive_memory]
                agent.news = False
                agent._say("up", "news_kept", {"note": note[:160]})
            if agent.crying:
                drive_left, agent.crying = cfg.listen_window, False
                agent._say("down", "takes_over", {"for": cfg.listen_window})
            driving = drive_left > 0 or i % cfg.drive_every == 0
            if drive_left > 0:
                drive_left -= 1
                if agent.fun_smooth > cfg.stuck_frac * agent.fun_long:
                    drive_left = 0  # learning again: hand back
            if driving:
                t1 = time.time()
                probs = partner.choose(list(screens), notes)
                p_secs += time.time() - t1
                p = probs[: len(BUTTONS)] / probs[: len(BUTTONS)].sum()  # "wait" is not a press
                button = BUTTONS[int(agent.rng.choice(len(BUTTONS), p=p))]
                agent.take(frame, button)
                drove += 1
            else:
                button = agent.act(frame)
            who.append(driving)
        else:
            button = agent.act(frame)
        s = intro(game.act(button))
        frame = game.screen()
        agent.feel(frame)
        if s.started:  # for the score only: AUTOMAT never sees any of this
            if intro_done is None:
                intro_done = i
            first.setdefault(s.map_id, i)
            tiles.add((s.map_id, s.x, s.y))
            for n, name in enumerate(BADGE_NAMES):
                if s.badges & (1 << n):
                    badges_at.setdefault(name, i)
            if cfg.until == "map" and s.map_id == cfg.goal_map:
                reached, ended_by = i, "goal_map"
                break
            if cfg.until == "gym" and (s.badges or s.map_id == HALL_OF_FAME):
                reached = i
                ended_by = "badge" if s.badges else "hall_of_fame"
                break
        if i % 5000 == 0:  # where it is so far, readable mid-run
            (out / "progress.json").write_text(
                json.dumps(
                    {
                        "step": i,
                        "seconds": round(time.time() - t0, 1),
                        "maps": {
                            map_name(m): t for m, t in sorted(first.items(), key=lambda kv: kv[1])
                        },
                        "tiles_true": len(tiles),
                        "badges": badges_at,
                        "messages_by_kind": agent.msg_counts,
                        "message_gain_so_far": round(
                            float(np.mean([g for _, g in agent.msg_gain])), 6
                        )
                        if agent.msg_gain
                        else None,
                    },
                    indent=1,
                )
            )
    game.close()
    with (out / "messages.jsonl").open("w") as f:
        for m in agent.msg_log:
            f.write(json.dumps(m) + "\n")
    with (out / "partner_looks.jsonl").open("w") as f:
        for row in looks:
            f.write(json.dumps(row) + "\n")
    summary = {
        "config": asdict(cfg),
        "reached_goal_at_step": reached,
        "ended_by": ended_by,
        "badges": badges_at,
        "steps": agent.step,
        "intro_done_at_step": intro_done,
        "seconds": round(time.time() - t0, 1),
        "first_entry": {str(m): t for m, t in first.items()},
        "maps": {map_name(m): t for m, t in sorted(first.items(), key=lambda kv: kv[1])},
        "tiles_true": len(tiles),
        "surprise_by_2000_steps": _blocks(agent.surprise, 2000),
        "self_model_error": round(float(np.mean(agent.self_err)), 5) if agent.self_err else None,
        "messages_by_kind": agent.msg_counts,
        "symbol_worth": {
            f"{s}:{BUTTONS[a]}": [round(v, 6), agent.sym_n[(s, a)]]
            for (s, a), v in sorted(agent.sym_q.items())
        },
        "codebook": channel.symbol,
        "channel": cfg.channel,
        "mode": cfg.mode,
        "memory": {
            "replay": cfg.replay,
            "forgotten": len(agent.forgot_age),
            "forgot_after_median_steps": _median(agent.forgot_age),
            "kept_age_median_steps": _median(
                (agent.step - agent.buf_t[: agent.size].cpu().numpy()).tolist()
            ),
        },
        "drive": {
            "steps_driven": drove,
            "notes_kept": notes,
            # fun on the step after each press, by who pressed: does the pretrained hand
            # find learning faster than its own curiosity does?
            "fun_after_driven": _mean_after(agent.fun_trace, who, True),
            "fun_after_own": _mean_after(agent.fun_trace, who, False),
        }
        if cfg.mode == "drive"
        else None,
        # Grounding, the deep-end way: how much a heard message lowers its prediction error
        # (error with the message zeroed minus error with it), per 10k steps. Above zero: the
        # message has come to mean something it can predict with.
        "message_gain_mean": round(float(np.mean([g for _, g in agent.msg_gain])), 6)
        if agent.msg_gain
        else None,
        "message_gain_by_10000_steps": [
            round(float(np.mean(v)), 6) if v else None
            for v in (
                [g for t, g in agent.msg_gain if b * 10000 <= t < (b + 1) * 10000]
                for b in range(agent.step // 10000 + 1)
            )
        ],
        "message_steps": len(agent.msg_gain),
        "rhythms": {
            "automat_surprise": top_periods(agent.surprise),
            # restarts of the partner's session leave no KL: skipped, not zero-filled
            "partner_kl": top_periods(
                [r["partner_kl"] for r in looks if r["partner_kl"] is not None]
            ),
        },
        "partner_compute": {
            "looks": len(looks),
            "seconds": round(p_secs, 1),
            "session_restarts": getattr(partner, "restarts", None),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
