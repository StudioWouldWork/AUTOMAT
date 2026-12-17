"""Reading the battle and the HP bars off the screen, so they no longer come from RAM.

A linear read-out (ridge) from the screen to three facts: is a battle on, the lead's HP bar and
the opponent's HP bar (as fractions, fitted on battle screens only). Two inputs are tried, the
frozen image JEPA's latent and the 72x80 pixels themselves, and each fact keeps whichever reads
it better on held-out runs. RAM labels the training screens; at play time only the screen is
read. HP is only drawn during a battle, so outside one AUTOMAT carries the last bar it saw,
as a player does.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.jepa import BATTLE, build, downsample, load_runs

LEAD_HP, LEAD_MAX, OPP_HP, OPP_MAX = 6, 24, 22, 25  # journey.ram_vector columns
FACTS = ("battle", "hp", "opp", "text")
CLASSES = ("battle", "text")  # yes or no facts, scored by accuracy; the rest are bar lengths
TEXT = 23


@dataclass
class ReaderConfig:
    data: tuple[str, ...]  # run folders with jepa/ data recorded with --data
    out: str
    val: tuple[str, ...] = ()  # held-out run folders; empty: the last tenth of `data`
    jepa: str = ""  # image jepa.pt; empty: pixels only
    ridge: float = 10.0
    device: str = "auto"


def labels(ram: np.ndarray) -> dict[str, np.ndarray]:
    if ram.shape[1] <= OPP_MAX:
        raise ValueError("these runs were recorded before max HP was logged: record new data")
    battle = np.isin(ram[:, BATTLE], (1, 2))
    lead = np.where(ram[:, LEAD_MAX] > 0, ram[:, LEAD_HP] / np.maximum(ram[:, LEAD_MAX], 1), np.nan)
    opp = np.where(ram[:, OPP_MAX] > 0, ram[:, OPP_HP] / np.maximum(ram[:, OPP_MAX], 1), np.nan)
    text = (ram[:, TEXT] > 0).astype(float)
    return {"battle": battle.astype(float), "hp": lead, "opp": opp, "text": text}


def rows_for(fact: str, lab: dict[str, np.ndarray]) -> np.ndarray:
    if fact in CLASSES:
        return np.ones(len(lab[fact]), bool)
    return (lab["battle"] > 0) & ~np.isnan(lab[fact])


class Encoder:
    """The frozen image JEPA's encoder, screens in, layer-normed latents out."""

    def __init__(self, path: str, device: str = "auto"):
        import torch  # pyright: ignore[reportMissingImports]

        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.latent = ck["config"]["latent"]
        self.dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        enc, _ = build(self.latent, 1)
        self.scale = ck["config"].get("scale", 2)
        enc(torch.zeros(1, 1, 144 // self.scale, 160 // self.scale, dtype=torch.uint8))
        enc.load_state_dict(ck["encoder"])
        self.enc = enc.to(self.dev).eval()

    def __call__(self, small: np.ndarray, batch: int = 1024) -> np.ndarray:
        """small: (n, H, W) uint8 at this encoder's scale."""
        torch, F = self.torch, self.torch.nn.functional
        out = []
        with torch.no_grad():
            for i in range(0, len(small), batch):
                x = torch.from_numpy(small[i : i + batch, None]).to(self.dev)
                out.append(F.layer_norm(self.enc(x), (self.latent,)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.latent), np.float32)


def fit(x: np.ndarray, y: np.ndarray, lam: float, chunk: int = 8192) -> dict[str, np.ndarray]:
    """Ridge on standardised inputs, with the normal equations summed in chunks."""
    mean = x.mean(0, dtype=np.float64)
    std = x.std(0, dtype=np.float64) + 1e-3
    d = x.shape[1] + 1
    a, b = np.zeros((d, d)), np.zeros(d)
    for i in range(0, len(x), chunk):
        z = np.hstack([(x[i : i + chunk] - mean) / std, np.ones((len(x[i : i + chunk]), 1))])
        a += z.T @ z
        b += z.T @ y[i : i + chunk]
    w = np.linalg.solve(a + lam * np.eye(d), b)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "w": w}


def apply(m: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    z = (x - m["mean"]) / m["std"]
    return z @ m["w"][:-1] + m["w"][-1]


def score(fact: str, got: np.ndarray, truth: np.ndarray) -> float:
    """battle: accuracy; HP: mean absolute error in fractions of the bar (lower is better)."""
    if fact in CLASSES:
        return float(((got > 0.5) == (truth > 0.5)).mean())
    return float(np.abs(np.clip(got, 0, 1) - truth).mean())


def train(cfg: ReaderConfig) -> dict[str, Any]:
    runs = load_runs(cfg.data)
    if cfg.val:
        val_runs = load_runs(cfg.val)
    else:  # the last tenth of each run, by time
        val_runs = [{k: v[len(v) * 9 // 10 :] for k, v in r.items()} for r in runs]
        runs = [{k: v[: len(v) * 9 // 10] for k, v in r.items()} for r in runs]
    frames = np.concatenate([r["frames"] for r in runs])
    vframes = np.concatenate([r["frames"] for r in val_runs])
    lab = labels(np.concatenate([r["ram"] for r in runs]))
    vlab = labels(np.concatenate([r["ram"] for r in val_runs]))
    inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "pixels": (
            frames.reshape(len(frames), -1).astype(np.float32),
            vframes.reshape(len(vframes), -1).astype(np.float32),
        )
    }
    if cfg.jepa:
        enc = Encoder(cfg.jepa, cfg.device)
        if enc.scale == 2:
            inputs["latent"] = (enc(frames), enc(vframes))
        else:  # the same screens at the encoder's resolution
            cut = (
                (lambda r: r)
                if cfg.val
                else (lambda r: {k: v[: len(v) * 9 // 10] for k, v in r.items()})
            )
            vcut = (
                (lambda r: r)
                if cfg.val
                else (lambda r: {k: v[len(v) * 9 // 10 :] for k, v in r.items()})
            )
            full = load_runs(cfg.data, enc.scale)
            vfull = load_runs(cfg.val, enc.scale) if cfg.val else full
            f = np.concatenate([cut(r)["frames"] for r in full])
            vf = np.concatenate([vcut(r)["frames"] for r in vfull])
            inputs["latent"] = (enc(f), enc(vf))
    report: dict[str, Any] = {"config": asdict(cfg), "train": len(frames), "val": len(vframes)}
    chosen: dict[str, np.ndarray] = {}
    for fact in FACTS:
        r, vr = rows_for(fact, lab), rows_for(fact, vlab)
        res: dict[str, Any] = {"train_rows": int(r.sum()), "val_rows": int(vr.sum())}
        best = None
        for kind, (x, vx) in inputs.items():
            if r.sum() < 50 or vr.sum() < 10:
                continue
            m = fit(x[r], lab[fact][r], cfg.ridge)
            s = score(fact, apply(m, vx[vr]), vlab[fact][vr])
            res[kind] = round(s, 4)
            better = best is None or (s > best[0] if fact in CLASSES else s < best[0])
            if better:
                best = (s, kind, m)
        if fact in CLASSES:  # "always no", to read accuracy against
            res["majority"] = round(float(max(vlab[fact].mean(), 1 - vlab[fact].mean())), 4)
        else:  # "always the mean bar", to read the error against
            res["mean_bar"] = round(
                score(fact, np.full(vr.sum(), lab[fact][r].mean()), vlab[fact][vr]), 4
            )
        if best is not None:
            res["chose"] = best[1]
            for k, v in best[2].items():
                chosen[f"{fact}.{k}"] = v
            chosen[f"{fact}.kind"] = np.array(best[1])
        report[fact] = res
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen["jepa"] = np.array(cfg.jepa)
    np.savez(out / "reader.npz", **chosen)  # pyright: ignore[reportArgumentType]
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def text_token(frame: np.ndarray) -> str:
    """What the text box says, as a token made from its pixels: the font is fixed, so the same
    words always draw the same pixels. It names the words without reading them."""
    box = frame[96:, :, :].mean(axis=2) < 128
    return "box:" + hashlib.blake2b(np.packbits(box).tobytes(), digest_size=6).hexdigest()


class ScreenReader:
    """Reads battle, lead HP and opponent HP off one RGB screen."""

    def __init__(self, path: str | Path, device: str = "auto"):
        d = np.load(path)
        self.models: dict[str, tuple[str, dict[str, np.ndarray]]] = {}
        for fact in FACTS:
            if f"{fact}.kind" in d:
                m = {k: d[f"{fact}.{k}"] for k in ("mean", "std", "w")}
                self.models[fact] = (str(d[f"{fact}.kind"]), m)
        jepa = str(d["jepa"])
        needs = any(kind == "latent" for kind, _ in self.models.values())
        self.enc = Encoder(jepa, device) if needs and jepa else None

    def read(self, frame: np.ndarray) -> dict[str, float]:
        small = downsample(frame.mean(axis=2).astype(np.uint8)[None])
        x = {"pixels": small.reshape(1, -1).astype(np.float32)}
        if self.enc is not None:
            gray = frame.mean(axis=2).astype(np.uint8)[None]
            x["latent"] = self.enc(downsample(gray, self.enc.scale))
        out = {}
        for fact, (kind, m) in self.models.items():
            v = float(apply(m, x[kind])[0])
            out[fact] = v if fact in CLASSES else min(max(v, 0.0), 1.0)
        return out
