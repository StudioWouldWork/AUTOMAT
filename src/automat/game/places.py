"""AUTOMAT's own place map, built live from what it sees.

Each screen goes through the image JEPA's encoder. If its latent is within `threshold` cosine
distance of a place already on the map, AUTOMAT is back there (a loop closure); otherwise it is
somewhere new and the place is added. On a fresh run the SLAM test scored this at 98% precision
and 83% recall against the RAM's true map (threshold 0.05), a little better than raw pixels.

Screens that are not a view of a place keep the last place: dialogue boxes and battles (the
latent reads both at 96 to 99%; the RAM flag is used here for now), and near-blank frames, the
fades through doors, which would otherwise become one "white" place joined to every door.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from automat.game.jepa import build, downsample

# The player's 16x16 sprite sits at screen pixels x 64-79, y 60-75: in the 72x80 downsample,
# rows 30-37 and columns 32-39. One pixel of margin each side.
PLAYER_ROWS = slice(29, 39)
PLAYER_COLS = slice(31, 41)


class LatentPlaces:
    def __init__(
        self,
        path: str | Path,
        threshold: float = 0.05,
        device: str = "auto",
        warmup: int = 500,
        capacity: int = 50000,
        blank_player: bool = True,
    ):
        import torch  # pyright: ignore[reportMissingImports]

        self.torch = torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.latent = ck["config"]["latent"]
        if ck["config"].get("context", 1) != 1:
            raise ValueError("places need an image JEPA (context 1); a clip encodes the approach")
        self.dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        enc, _ = build(self.latent, 1)
        self.scale = ck["config"].get("scale", 2)
        h, w = 144 // self.scale, 160 // self.scale
        enc(torch.zeros(1, 1, h, w, dtype=torch.uint8))
        enc.load_state_dict(ck["encoder"])
        self.enc = enc.to(self.dev).eval()
        self.threshold = threshold
        self.blank_player = blank_player
        self.protos = torch.zeros((capacity, self.latent), device=self.dev)
        self.n = 0
        self.center = torch.zeros(self.latent, device=self.dev)
        self.seen = 0
        self.warmup = warmup  # the centre is the mean latent of the first `warmup` views
        self.place = 0
        self.closures = 0  # steps recognised as a place already on the map
        self.jump = 0.0
        self._last: Any = None

    def _latent(self, frame: np.ndarray) -> Any:
        torch, F = self.torch, self.torch.nn.functional
        gray = frame.mean(axis=2).astype(np.uint8)[None]
        small = downsample(gray, self.scale)
        # The player is always drawn mid-screen. Which way it faces changed the latent, so one
        # tile became up to four places, and a press that only turned it looked like a move to
        # a new place: a blocked step never became a wall (the Pallet stall). Blank it out.
        if self.blank_player:
            k = 2 // self.scale  # the sprite slices are in 72x80 pixels
            rows = slice(PLAYER_ROWS.start * k, PLAYER_ROWS.stop * k)
            cols = slice(PLAYER_COLS.start * k, PLAYER_COLS.stop * k)
            small[0, rows, cols] = np.median(small)
        x = torch.from_numpy(small).to(self.dev)[None]
        with torch.no_grad():
            return F.layer_norm(self.enc(x), (self.latent,))[0]

    def view(self, frame: np.ndarray, text: bool, battle: bool) -> int:
        """The place this screen shows, or the last place if it shows no place.

        Also sets `jump`: how far its view moved since the last screen (cosine distance between
        the two latents, every screen counted). That is Bayesian surprise, a change of belief
        about what is going on, where the count models give Shannon surprise, the improbability
        of an outcome. On these runs Shannon surprise at the place level peaked on ordinary
        walks through new ground; a door's fade, a battle's swirl or a text box should move the
        view far more than one step does.
        """
        z = self._latent(frame)
        if self._last is not None:
            a, b = z - self.center, self._last - self.center
            self.jump = float(1.0 - (a @ b) / (a.norm() * b.norm() + 1e-9))
        self._last = z
        if text or battle or float(frame.std()) < 8.0:
            return self.place
        if self.seen < self.warmup:
            self.center += (z - self.center) / (self.seen + 1)
        self.seen += 1
        v = z - self.center
        if float(v.norm()) < 1e-6:
            # The screen is the centre itself (the first view after warm-up began, held still):
            # it has no direction, so it matches nothing, and before this every repeat of it
            # minted a new place (50,000 in one bedroom, talk2 sym-s0). It is the last place.
            self.closures += 1
            return self.place
        v = v / (v.norm() + 1e-9)
        if self.n:
            p = self.protos[: self.n]
            p = p - self.center
            sims = (p / (p.norm(dim=1, keepdim=True) + 1e-9)) @ v
            j = int(sims.argmax())
            if 1.0 - float(sims[j]) <= self.threshold:
                self.place = j
                self.closures += 1
                return j
        if self.n < len(self.protos):
            self.protos[self.n] = z
            self.place = self.n
            self.n += 1
        return self.place
