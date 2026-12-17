"""Stage 3: a first Pokémon JEPA, trained on AUTOMAT's own play.

The journey runs record, for every step, the screen after the press, the button and a small RAM
vector (`journey.DataWriter`). This trains a joint-embedding predictive model on those
transitions: an encoder turns a screen into a latent, and a predictor, given the latent and the
button pressed, predicts the latent of the next screen. The target is a slow moving average of
the encoder (as in I-JEPA and V-JEPA), and a variance term stops the latents collapsing to a
point, the JEPA version of the dark room.

The prediction error in latent space is the candidate surprise signal that replaces the count
models' hand-picked slots. The report checks the three things that decide whether it can:

- it predicts better than "nothing changes" on places it trained on, and on a place it never saw
  (a held-out map), since the count models' failure was that they cannot generalise;
- its error is high where the game really surprises (a map change, a battle starting, text
  appearing) and low on an ordinary step;
- the latent holds the facts the hand-picked slots held: a linear read-out of position, battle
  and text from the latent alone.

Needs torch (the `gpu` extra). Runs on the local GPU; CPU works for a smoke test.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Columns of the journey RAM vector (journey.ram_vector).
MAP, X, Y, BATTLE = 0, 1, 2, 3
TEXT = 23
N_ACTIONS = 9  # journey.ACTIONS


@dataclass
class JepaConfig:
    data: tuple[str, ...]  # run folders (each with jepa/chunk*.npz) or jepa folders
    out: str
    holdout_map: int = 39  # a place it never trains on: Blue's house by default
    steps: int = 20000
    batch: int = 256
    lr: float = 3e-4
    latent: int = 256
    ema: float = 0.996
    var_weight: float = 1.0
    seed: int = 0
    device: str = "auto"
    context: int = 1  # frames the encoder sees: 1 an image JEPA, 4 a short video clip
    scale: int = 2  # 2: screens pooled to 72x80; 1: the full 144x160, thin bars and all
    val_share: float = 0.1  # the last tenth of the seen-place transitions, by time


def downsample(frames: np.ndarray, scale: int = 2) -> np.ndarray:
    """scale x average pooling: (n, 144, 160) -> (n, 72, 80) at 2, unchanged at 1. uint8."""
    if scale == 1:
        return frames.astype(np.uint8)
    h, w = frames.shape[1] // 2 * 2, frames.shape[2] // 2 * 2
    small = frames[:, :h, :w].reshape(len(frames), h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    return small.astype(np.uint8)


def load_runs(paths: tuple[str, ...], scale: int = 2) -> list[dict[str, np.ndarray]]:
    """One dict per run: frames downsampled 2x to 72x80, actions, RAM, in time order."""
    runs = []
    for p in paths:
        folder = Path(p)
        if (folder / "jepa").is_dir():
            folder = folder / "jepa"
        files = sorted(folder.glob("chunk*.npz"))
        if not files:
            raise FileNotFoundError(f"no chunk*.npz in {folder}")
        parts = [np.load(f) for f in files]
        frames = np.concatenate([d["frames"] for d in parts])
        runs.append(
            {
                "frames": downsample(frames, scale),
                "actions": np.concatenate([d["actions"] for d in parts]).astype(np.int64),
                "ram": np.concatenate([d["ram"] for d in parts]),
            }
        )
    width = max(r["ram"].shape[1] for r in runs) if runs else 0
    for r in runs:  # older runs logged no max HP (columns 24, 25): pad them with zeros
        if r["ram"].shape[1] < width:
            r["ram"] = np.pad(r["ram"], ((0, 0), (0, width - r["ram"].shape[1])))
    return runs


def transitions(runs: list[dict[str, np.ndarray]], context: int = 1) -> dict[str, np.ndarray]:
    """Frame t-1 and the press at t give frame t (each saved frame is the screen after its
    press). Indexes into one concatenated frame array, never across runs."""
    frames, ram, src, dst, act = [], [], [], [], []
    base = 0
    for r in runs:
        n = len(r["frames"])
        frames.append(r["frames"])
        ram.append(r["ram"])
        idx = np.arange(context, n)  # the source clip needs `context` frames inside this run
        src.append(base + idx - 1)
        dst.append(base + idx)
        act.append(r["actions"][1:])
        base += n
    return {
        "frames": np.concatenate(frames),
        "ram": np.concatenate(ram),
        "src": np.concatenate(src),
        "dst": np.concatenate(dst),
        "act": np.concatenate(act),
    }


def split(t: dict[str, np.ndarray], holdout_map: int, val_share: float) -> dict[str, np.ndarray]:
    """train / val (seen places, later in time) / held-out map (never trained on)."""
    ram = t["ram"]
    held = (ram[t["src"], MAP] == holdout_map) | (ram[t["dst"], MAP] == holdout_map)
    seen = np.flatnonzero(~held)
    cut = int(len(seen) * (1 - val_share))
    return {"train": seen[:cut], "val": seen[cut:], "holdout": np.flatnonzero(held)}


def kinds(t: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """What really happened on each transition, from RAM: the events surprise should mark."""
    a, b = t["ram"][t["src"][rows]], t["ram"][t["dst"][rows]]
    moved = (a[:, X] != b[:, X]) | (a[:, Y] != b[:, Y])
    map_change = a[:, MAP] != b[:, MAP]
    battle_start = (a[:, BATTLE] == 0) & (b[:, BATTLE] > 0)
    text_on = (a[:, TEXT] == 0) & (b[:, TEXT] == 1)
    special = map_change | battle_start | text_on
    return {
        "map_change": map_change,
        "battle_start": battle_start,
        "text_appears": text_on,
        "walk": moved & ~special,
        "nothing_moved": ~moved & ~special & (b[:, BATTLE] == 0),
    }


def build(latent: int, context: int = 1) -> tuple[Any, Any]:
    import torch  # pyright: ignore[reportMissingImports]
    from torch import nn  # pyright: ignore[reportMissingImports]

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(context, 32, 4, 2, 1),
                nn.GELU(),
                nn.Conv2d(32, 64, 4, 2, 1),
                nn.GELU(),
                nn.Conv2d(64, 128, 3, 2, 1),
                nn.GELU(),
                nn.Conv2d(128, 128, 3, 2, 1),
                nn.GELU(),
                nn.Flatten(),
                nn.LazyLinear(latent),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: (batch, H, W) one frame each, or (batch, context, H, W) a clip, oldest first."""
            x = x.unsqueeze(1) if x.dim() == 3 else x
            return self.net(x.float() / 255.0)

    class Predictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.act = nn.Embedding(N_ACTIONS, 32)
            self.net = nn.Sequential(
                nn.Linear(latent + 32, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                nn.Linear(512, latent),
            )  # fmt: skip

        def forward(self, z: torch.Tensor, base: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            """z: the online latent of this screen; base: this screen's own (standardised)
            target latent, so the predictor starts from 'nothing changes' and learns the change
            the button makes."""
            return base + self.net(torch.cat([z, self.act(a)], dim=1))

    return Encoder(), Predictor()


def train(cfg: JepaConfig) -> dict[str, Any]:
    import torch  # pyright: ignore[reportMissingImports]
    import torch.nn.functional as F  # pyright: ignore[reportMissingImports]

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    t = transitions(load_runs(cfg.data, cfg.scale), cfg.context)
    parts = split(t, cfg.holdout_map, cfg.val_share)
    frames = torch.from_numpy(t["frames"]).to(dev)
    src = torch.from_numpy(t["src"]).to(dev)
    dst = torch.from_numpy(t["dst"]).to(dev)
    act = torch.from_numpy(t["act"]).to(dev)

    offsets = torch.arange(-(cfg.context - 1), 1, device=dev)

    def clip(idx: torch.Tensor) -> torch.Tensor:
        """The clip ending at each frame index: (batch, context, H, W), oldest first."""
        return frames[idx[:, None] + offsets]

    enc, pred = build(cfg.latent, cfg.context)
    enc, pred = enc.to(dev), pred.to(dev)
    enc(clip(torch.tensor([cfg.context, cfg.context], device=dev)))  # materialise the lazy layer
    target = copy.deepcopy(enc).requires_grad_(False)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=cfg.lr, weight_decay=0.01)

    # The target latent is standardised per dimension with running statistics, so an error of
    # 1.0 means no better than guessing the average screen, and 0 means exact.
    stats = {"mu": torch.zeros(cfg.latent, device=dev), "sd": torch.ones(cfg.latent, device=dev)}

    def norm(v: torch.Tensor) -> torch.Tensor:
        return (v - stats["mu"]) / stats["sd"]

    def online(rows: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(enc(clip(which[rows])), (cfg.latent,))

    train_rows = torch.from_numpy(parts["train"]).to(dev)
    log = []
    start = time.time()
    for step in range(cfg.steps):
        rows = train_rows[torch.randint(len(train_rows), (cfg.batch,), device=dev)]
        z = enc(clip(src[rows]))
        with torch.no_grad():
            tz = target(clip(dst[rows]))
            m = 0.0 if step == 0 else 0.99
            stats["mu"].mul_(m).add_(tz.mean(0), alpha=1 - m)
            stats["sd"].mul_(m).add_(tz.std(0) + 1e-3, alpha=1 - m)
            base = norm(target(clip(src[rows])))
        guess = pred(F.layer_norm(z, (cfg.latent,)), base, act[rows])
        loss_pred = F.mse_loss(guess, norm(tz))
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        loss_var = F.relu(1.0 - std).mean()
        loss = loss_pred + cfg.var_weight * loss_var
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p_t, p in zip(target.parameters(), enc.parameters(), strict=True):
                p_t.mul_(cfg.ema).add_(p.detach(), alpha=1 - cfg.ema)
        if step % 500 == 0 or step == cfg.steps - 1:
            log.append(
                {"step": step, "pred": round(loss_pred.item(), 4), "var": round(loss_var.item(), 4)}
            )

    @torch.no_grad()
    def errors(rows_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per transition: JEPA error, the 'nothing changes' error, and the latent of the source."""
        e, e0, zs = [], [], []
        for i in range(0, len(rows_np), 1024):
            rows = torch.from_numpy(rows_np[i : i + 1024]).to(dev)
            z = online(rows, src)
            tz = norm(target(clip(dst[rows])))
            base = norm(target(clip(src[rows])))
            e.append(((pred(z, base, act[rows]) - tz) ** 2).mean(1).cpu())
            e0.append(((base - tz) ** 2).mean(1).cpu())
            zs.append(z.cpu())
        return torch.cat(e).numpy(), torch.cat(e0).numpy(), torch.cat(zs).numpy()

    report: dict[str, Any] = {
        "config": asdict(cfg),
        "device": dev,
        "train_seconds": round(time.time() - start, 1),
        "transitions": {k: int(len(v)) for k, v in parts.items()},
        "log": log,
    }
    latents = {}
    for name in ("train", "val", "holdout"):
        rows = parts[name]
        if name == "train" and len(rows) > 20000:
            rows = np.sort(rng.choice(rows, 20000, replace=False))
        if not len(rows):
            report[name] = None
            continue
        e, e0, z = errors(rows)
        latents[name] = (rows, z)
        by_kind = {
            k: round(float(e[m].mean()), 4) if m.any() else None for k, m in kinds(t, rows).items()
        }
        report[name] = {
            "jepa_error": round(float(e.mean()), 4),
            "no_change_error": round(float(e0.mean()), 4),
            "ratio": round(float(e.mean() / max(e0.mean(), 1e-9)), 3),
            "error_by_kind": by_kind,
        }
    report["probe"] = probe(t, latents)
    torch.save(
        {
            "encoder": enc.state_dict(),
            "predictor": pred.state_dict(),
            "train_maps": sorted(set(t["ram"][t["src"][parts["train"]], MAP].tolist())),
            "target": target.state_dict(),
            "stats": stats,
            "config": asdict(cfg),
        },
        out / "jepa.pt",
    )
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def probe(
    t: dict[str, np.ndarray], latents: dict[str, tuple[np.ndarray, np.ndarray]]
) -> dict[str, Any]:
    """Ridge read-out from latent to x, y (R²) and battle, text (accuracy), fit on train."""
    if "train" not in latents:
        return {}
    rows, z = latents["train"]
    zm, zs = z.mean(0), z.std(0) + 1e-6

    def design(zz: np.ndarray) -> np.ndarray:
        return np.hstack([(zz - zm) / zs, np.ones((len(zz), 1))])

    ram = t["ram"][t["src"][rows]]
    targets = {
        "x": ram[:, X],
        "y": ram[:, Y],
        "battle": ram[:, BATTLE] > 0,
        "text": ram[:, TEXT] > 0,
    }
    a = design(z)
    w = np.linalg.solve(
        a.T @ a + 1.0 * np.eye(a.shape[1]),
        a.T @ np.stack([v.astype(float) for v in targets.values()], 1),
    )
    out: dict[str, Any] = {}
    for name, (r, zz) in latents.items():
        if name == "train":
            continue
        got = design(zz) @ w
        truth = t["ram"][t["src"][r]]
        res = {}
        for j, (k, col) in enumerate((("x", X), ("y", Y))):
            y_true = truth[:, col].astype(float)
            ss = ((y_true - y_true.mean()) ** 2).sum()
            res[f"{k}_r2"] = round(float(1 - ((y_true - got[:, j]) ** 2).sum() / max(ss, 1e-9)), 3)
        res["battle_acc"] = round(float(((got[:, 2] > 0.5) == (truth[:, BATTLE] > 0)).mean()), 3)
        res["text_acc"] = round(float(((got[:, 3] > 0.5) == (truth[:, TEXT] > 0)).mean()), 3)
        maps = sorted(set(t["ram"][t["src"][rows], MAP].tolist()))
        res["map_acc"] = (
            map_acc(maps, ram[:, MAP], z, truth[:, MAP], zz) if name != "holdout" else None
        )
        res["battle_base"] = round(
            float(max((truth[:, BATTLE] > 0).mean(), (truth[:, BATTLE] == 0).mean())), 3
        )
        res["text_base"] = round(
            float(max((truth[:, TEXT] > 0).mean(), (truth[:, TEXT] == 0).mean())), 3
        )
        if ram.shape[1] > 24:  # HP bar on battle screens, graded only: never trained on
            res["hp_mae"], res["hp_base"] = hp_probe(ram, z, truth, zz)
        out[name] = res
    return out


def hp_probe(
    ram: np.ndarray, z: np.ndarray, truth: np.ndarray, zz: np.ndarray
) -> tuple[float | None, float | None]:
    """The lead's HP fraction on battle screens, read linearly from the latent: mean absolute
    error, and the error of always guessing the mean."""

    def frac(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ok = (r[:, BATTLE] > 0) & (r[:, 24] > 0)
        return ok, np.where(ok, r[:, 6] / np.maximum(r[:, 24], 1), 0.0)

    ok, y = frac(ram)
    vok, vy = frac(truth)
    if ok.sum() < 50 or vok.sum() < 10:
        return None, None
    zt = z[ok]
    zm, zs = zt.mean(0), zt.std(0) + 1e-6
    a = np.hstack([(zt - zm) / zs, np.ones((len(zt), 1))])
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y[ok])
    got = np.hstack([(zz[vok] - zm) / zs, np.ones((int(vok.sum()), 1))]) @ w
    mae = float(np.abs(np.clip(got, 0, 1) - vy[vok]).mean())
    base = float(np.abs(y[ok].mean() - vy[vok]).mean())
    return round(mae, 4), round(base, 4)


def map_acc(
    maps: list[int], train_maps: np.ndarray, z: np.ndarray, truth: np.ndarray, zz: np.ndarray
) -> float:
    """Which room is it in, read linearly from the latent (one ridge per map, highest wins).
    Screen x, y are not a fair test: the camera follows the player, who is always mid-screen."""
    zm, zs = z.mean(0), z.std(0) + 1e-6
    a = np.hstack([(z - zm) / zs, np.ones((len(z), 1))])
    y = np.stack([(train_maps == m).astype(float) for m in maps], 1)
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y)
    got = np.array(maps)[(np.hstack([(zz - zm) / zs, np.ones((len(zz), 1))]) @ w).argmax(1)]
    return round(float((got == truth).mean()), 3)
