"""Vibe-JEPA prototype 1: the picture's surprise as V-JEPA 2's own prediction error.

    uv run --no-project --with torch==2.15.0 --with "transformers>=4.57" --with numpy \
        python scripts/vjepa_surprise.py CURVES_DIR [CURVES_DIR ...]

V-JEPA 2 (ViT-L, 256 px) was trained to predict the embeddings of masked parts of a video from
the rest. Here the masked part is always the future: for each second k of the film, the encoder
sees only the 3 s before it (12 frames at 4 fps), the predictor fills in the embeddings of second
k (4 frames, 2 tubelets), and the surprise is the mean L1 distance to what the encoder makes of
second k when it sees all 4 s. That is prediction error in embedding space, not change: a shot
that goes on as expected scores low however much moves, an unforeseen cut scores high.

Runs in its own environment because V-JEPA 2 needs a newer transformers than MiniCPM-o's pin.
Writes CURVES_DIR/vjepa.npz: `surprise` per second (the curves.npz grid), `change` (1 - cosine of
consecutive seconds' embeddings, the old kind of measure, for comparison) and `emb` (each second's
mean embedding, float16), for the keep policy's embedding-space score and for regrouping.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

MODEL = "facebook/vjepa2-vitl-fpc64-256"
FPS, PAST, FUT, PX, BATCH = 4, 12, 4, 256, 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frames(video: Path):
    """The film at FPS frames per second, short side scaled to PX and centre-cropped, one frame
    at a time (the whole film would not fit in memory)."""
    vf = f"fps={FPS},scale={PX}:{PX}:force_original_aspect_ratio=increase,crop={PX}:{PX}"
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf, "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    assert p.stdout is not None
    n = PX * PX * 3
    while (buf := p.stdout.read(n)) and len(buf) == n:
        yield ((np.frombuffer(buf, np.uint8).reshape(PX, PX, 3) / 255.0 - MEAN) / STD).astype(
            np.float32
        )
    p.wait()


@torch.inference_mode()
def score(model, clips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """clips: (B, PAST+FUT, H, W, 3). Returns (surprise, mean embedding of the future) per clip."""
    dev = model.device
    x = torch.from_numpy(clips).permute(0, 1, 4, 2, 3).to(dev, torch.float16)  # B T C H W
    full = model.encoder(x).last_hidden_state  # targets: the encoder sees all 4 s
    past = model.encoder(x[:, :PAST]).last_hidden_state  # context: only the 3 s before
    b, n_past, d = past.shape
    n = full.shape[1]
    ctx = torch.zeros_like(full)
    ctx[:, :n_past] = past
    ar = torch.arange(n, device=dev)
    cm = [ar[:n_past].unsqueeze(0).repeat(b, 1)]
    tm = [ar[n_past:].unsqueeze(0).repeat(b, 1)]
    pred = model.predictor(encoder_hidden_states=ctx, context_mask=cm, target_mask=tm)
    p = pred.last_hidden_state.float()
    t = full[:, n_past:].float()
    # as in V-JEPA training: L1 to layer-normed targets
    t = torch.nn.functional.layer_norm(t, (d,))
    p = torch.nn.functional.layer_norm(p, (d,))
    return (p - t).abs().mean((1, 2)).cpu().numpy(), full[:, n_past:].float().mean(1).cpu().numpy()


def main() -> None:
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    for d in [Path(a).expanduser() for a in sys.argv[1:]]:
        n_sec = len(np.load(d / "curves.npz")["t"])
        video = next(p for p in d.glob("clip.*") if p.suffix != ".wav")
        surprise = np.full(n_sec, np.nan)
        emb = np.zeros((n_sec, model.config.hidden_size), np.float16)
        ring: list[np.ndarray] = []
        batch, ks = [], []

        for i, fr in enumerate(frames(video)):
            ring.append(fr)
            if len(ring) > PAST + FUT:
                ring.pop(0)
            # second k is complete when frame 4k+3 has arrived
            if (i + 1) % FPS == 0 and len(ring) == PAST + FUT:
                k = (i + 1) // FPS - 1
                if k >= n_sec:
                    break
                batch.append(np.stack(ring))
                ks.append(k)
                if len(batch) == BATCH:
                    surprise[ks], emb[ks] = score(model, np.stack(batch))
                    batch, ks = [], []
                    if k % 600 < BATCH:
                        print(f"{d.name} {k} s", flush=True)
        if batch:
            surprise[ks], emb[ks] = score(model, np.stack(batch))
        e = emb.astype(np.float32)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        change = np.r_[np.nan, 1 - (e[1:] * e[:-1]).sum(1)]
        np.savez(d / "vjepa.npz", surprise=surprise, change=change, emb=emb)
        print(d.name, "done", int(np.isfinite(surprise).sum()), "s", flush=True)


if __name__ == "__main__":
    main()
