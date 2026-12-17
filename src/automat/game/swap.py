"""The swap test, first half: does the JEPA's surprise do the job the count models' does, in
places neither has seen?

A journey runs as usual, driven by the count models on the hand-picked RAM fields. A frozen
JEPA rides along: at every step it predicts the next screen's latent from this screen and the
button, and its error is logged beside the count models' surprise. Afterwards both signals are
scored the same way, separately on maps the JEPA trained on and on new ones:

- marks events: how well each separates real surprises (a map change, a battle starting, text
  appearing) from an ordinary step, as an AUC (0.5 is chance, 1.0 perfect);
- habituates: whether surprise on a new map falls as AUTOMAT gets to know it (first 300 steps
  there against the last 300), the property the memory and the skills rely on.

`--jepa-online` lets the JEPA keep learning during the run, so it can habituate too.

The second half, the JEPA driving curiosity and episode cuts, comes once this says it is worth it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from automat.game.jepa import BATTLE, MAP, TEXT, X, Y, build, downsample

ACTION_INDEX = {
    a: i for i, a in enumerate(("a", "b", "start", "select", "up", "down", "left", "right", "wait"))
}


class JepaScorer:
    """JEPA surprise: error between its predicted next latent and the real one, per step.

    Frozen by default. With `online`, it keeps learning while AUTOMAT plays, the way the count
    models do: every `every` steps one gradient step on a batch drawn from the recent
    transitions (a replay buffer). Only the predictor learns; the encoder and its target stay
    frozen, so the latent space, and what an error of 1.0 means, stay fixed (letting the
    encoder move too made the error scale drift upward within a few hundred steps). A frozen
    JEPA cannot habituate to a new route; the swap test showed its surprise staying flat there
    while the count models' fell to a third.
    """

    def __init__(
        self,
        path: str | Path,
        device: str = "auto",
        online: bool = False,
        lr: float = 1e-4,
        every: int = 4,
        batch: int = 64,
        buffer: int = 10000,
    ):
        import torch  # pyright: ignore[reportMissingImports]

        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        latent = ck["config"]["latent"]
        self.context = ck["config"].get("context", 1)
        self.scale = ck["config"].get("scale", 2)
        hw = (144 // self.scale, 160 // self.scale)
        self.dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        enc, pred = build(latent, self.context)
        blank = torch.zeros(1, self.context, *hw, dtype=torch.uint8)
        enc(blank)  # materialise the lazy layer
        target, _ = build(latent, self.context)
        target(blank)
        enc.load_state_dict(ck["encoder"])
        pred.load_state_dict(ck["predictor"])
        target.load_state_dict(ck["target"])
        self.enc, self.pred, self.target = (m.to(self.dev).eval() for m in (enc, pred, target))
        self.mu = ck["stats"]["mu"].to(self.dev)
        self.sd = ck["stats"]["sd"].to(self.dev)
        self.latent = latent
        self.train_maps = set(ck.get("train_maps", []))
        self._prev: Any = None
        self.online, self.every, self.batch = online, every, batch
        self.n = 0
        self.updates = 0
        if online:
            self.pred.train()
            self.opt = torch.optim.AdamW(self.pred.parameters(), lr=lr, weight_decay=0.01)
            shape = (buffer, self.context, *hw)
            self.buf_src = torch.zeros(shape, dtype=torch.uint8, device=self.dev)
            self.buf_dst = torch.zeros_like(self.buf_src)
            self.buf_act = torch.zeros(buffer, dtype=torch.long, device=self.dev)
            self.size = buffer

    def reset(self, frame: np.ndarray) -> None:
        self._prev = self._frame(frame).repeat(1, self.context, 1, 1)

    def _frame(self, frame: np.ndarray) -> Any:
        """One screen as (1, 1, 72, 80)."""
        gray = frame.mean(axis=2).astype(np.uint8)[None]
        return self.torch.from_numpy(downsample(gray, self.scale)).to(self.dev)[None]

    def step(self, action: str, frame: np.ndarray) -> float:
        torch, F = self.torch, self.torch.nn.functional
        cur = torch.cat([self._prev[:, 1:], self._frame(frame)], dim=1)  # the clip ending now
        with torch.no_grad():
            z = F.layer_norm(self.enc(self._prev), (self.latent,))
            base = (self.target(self._prev) - self.mu) / self.sd
            a = torch.tensor([ACTION_INDEX[action]], device=self.dev)
            guess = self.pred(z, base, a)
            tz = (self.target(cur) - self.mu) / self.sd
            err = float(((guess - tz) ** 2).mean())
        if self.online:
            i = self.n % self.size
            self.buf_src[i], self.buf_dst[i], self.buf_act[i] = self._prev[0], cur[0], a[0]
            self.n += 1
            if self.n % self.every == 0:
                self._learn()
        self._prev = cur
        return err

    def _learn(self) -> None:
        torch, F = self.torch, self.torch.nn.functional
        rows = torch.randint(min(self.n, self.size), (self.batch,), device=self.dev)
        src, dst, act = self.buf_src[rows], self.buf_dst[rows], self.buf_act[rows]
        with torch.no_grad():
            z = F.layer_norm(self.enc(src), (self.latent,))
            tz = (self.target(dst) - self.mu) / self.sd
            base = (self.target(src) - self.mu) / self.sd
        loss = F.mse_loss(self.pred(z, base, act), tz)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.updates += 1


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Chance that a random event step scores above a random ordinary step (ties count half)."""
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="stable")
    sorted_v = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(sorted_v):  # average ranks over ties
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return round(float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)


def analyse(
    rows: list[dict[str, Any]],
    train_maps: set[int],
    signals: tuple[str, ...] = ("count", "jepa"),
    lag: int = 4,
) -> dict[str, Any]:
    """rows: per step {ram_prev, ram_cur, and a value per signal}. Scores each signal.
    "place" is the count models' surprise at where it ended up (the map slot): with a latent
    place map, surprise at the level of places."""
    if not rows:
        return {}
    a = np.array([r["ram_prev"] for r in rows])
    b = np.array([r["ram_cur"] for r in rows])
    maps = b[:, MAP]
    kinds = {
        "map": a[:, MAP] != b[:, MAP],
        "battle": (a[:, BATTLE] == 0) & (b[:, BATTLE] > 0),
        "text": (a[:, TEXT] == 0) & (b[:, TEXT] == 1),
    }
    special = kinds["map"] | kinds["battle"] | kinds["text"]
    walk = ((a[:, X] != b[:, X]) | (a[:, Y] != b[:, Y])) & ~special
    seen = np.isin(maps, list(train_maps))
    out: dict[str, Any] = {"steps": len(rows), "new_map_steps": int((~seen).sum())}
    for sig in signals:
        v = np.array([r[sig] for r in rows], dtype=float)
        res: dict[str, Any] = {}
        # A screen effect plays out over the steps after the RAM flag flips (the battle swirl,
        # the door fade), so a signal read off the screen peaks one to four steps late. Also
        # score its largest value over this step and the next `lag` (the "_late" AUC).
        late = np.array([v[i : i + lag + 1].max() for i in range(len(v))])
        for name, m in (("seen_maps", seen), ("new_maps", ~seen)):
            res[f"event_auc_{name}"] = auc(v[m & special], v[m & walk])
            res[f"event_auc_{name}_late"] = auc(late[m & special], late[m & walk])
            for kind, km in kinds.items():
                res[f"{kind}_auc_{name}_late"] = auc(late[m & km], late[m & walk])
        habit = {}
        for mp in sorted(set(maps[~seen].tolist())):
            vm = v[maps == mp]
            if len(vm) >= 1000:
                habit[int(mp)] = round(float(vm[-300:].mean() / max(vm[:300].mean(), 1e-9)), 3)
        res["late_over_early_on_new_maps"] = habit  # under 1: it habituates
        out[sig] = res
    return out
