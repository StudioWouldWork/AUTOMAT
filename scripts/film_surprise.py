"""Surprise curves for a film, one value per duplex unit (about 1 s) for each stream.

    uv run python scripts/film_surprise.py VIDEO OUT_DIR [--srt SUBS.srt] [--seconds N]

Writes OUT_DIR/curves.npz (t, and video_/audio_/omni_ x kl/speak/entropy, embed, shot, loud,
text) and OUT_DIR/words.json (timed subtitle words with their bits). Without --srt the subtitles
come from Whisper (word timestamps). The first N seconds are used if --seconds is given.
"""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from automat.bench.carryover import Reader
from automat.bench.film import Word, per_second, srt_words
from automat.surprise.audio import load_mono
from automat.surprise.base import Clip
from automat.surprise.minicpm import SAMPLE_RATE, MiniCPMo, duplex_units, video_frames
from automat.surprise.text_lm import free_gpu

WHISPER = "openai/whisper-large-v3-turbo"
CHUNK, CONTEXT = 400, 400  # subtitle words scored per pass, and earlier words read before them

ap = argparse.ArgumentParser()
ap.add_argument("video", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--srt", type=Path)
ap.add_argument("--seconds", type=float)
ap.add_argument("--modes", default="video,audio,omni", help="MiniCPM-o passes to run")
args = ap.parse_args()
out: Path = args.out
out.mkdir(parents=True, exist_ok=True)

# 1. the clip: video (cut to --seconds without re-encoding) and 16 kHz mono sound
video, wav = out / ("clip" + args.video.suffix), out / "clip.wav"
cut = ["-t", str(args.seconds)] if args.seconds else []
if not video.exists():
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(args.video), *cut, "-c", "copy",
                    "-an", str(video)], check=True)  # fmt: skip
if not wav.exists():
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(args.video), *cut, "-ac", "1",
                    "-ar", str(SAMPLE_RATE), str(wav)], check=True)  # fmt: skip
x, sr = load_mono(wav, SAMPLE_RATE)
units = duplex_units(len(x), sr)
grid = np.array([b / sr for _, b in units])
curves: dict[str, np.ndarray] = {}

# 2. subtitle words
subs = out / "subs.json"
if args.srt:
    words = [w for w in srt_words(args.srt) if w.end <= grid[-1]]
elif subs.exists():
    words = [Word(**w) for w in json.loads(subs.read_text())]
else:
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import pipeline  # pyright: ignore

    asr = pipeline(
        "automatic-speech-recognition", model=WHISPER, torch_dtype=torch.float16, device="cuda"
    )
    # Our own 30 s windows, one at a time: the pipeline's overlapping chunks trip over a
    # missing timestamp when it stitches word timestamps (transformers 4.51), and word
    # timestamps keep cross-attention weights, which do not fit in 16 GB at batch 8.
    words = []
    step = 30 * sr
    for s0 in range(0, len(x), step):
        res = asr(
            {"raw": x[s0 : s0 + step].astype(np.float32), "sampling_rate": sr},
            return_timestamps="word",
        )
        for c in res["chunks"]:  # pyright: ignore
            a0, b0 = c["timestamp"]
            if c["text"].strip() and a0 is not None:
                off = s0 / sr
                words.append(
                    Word(c["text"].strip(), off + a0, off + (b0 if b0 is not None else a0))
                )
    subs.write_text(json.dumps([asdict(w) for w in words]))
    del asr
    free_gpu()
print(f"{len(words)} subtitle words over {grid[-1]:.0f} s")

# 3. MiniCPM-o watching, listening, and both; the vision tower's frame embeddings
#    (saved on their own, so a later failure does not cost the slow part)
cache = out / "minicpm.npz"
if cache.exists():
    curves.update(dict(np.load(cache)))
else:
    clip = Clip(id=out.name, audio=wav, video=video)
    for mode in args.modes.split(","):
        m = MiniCPMo(mode=mode)
        t, vals = m.duplex_values(clip)
        assert len(t) == len(grid) - 1  # the first unit has no KL, so it is not reported
        for k, v in vals.items():
            curves[f"{mode}_{k}"] = np.concatenate([[np.nan], v])
        print(mode, "done")
    import torch  # pyright: ignore[reportMissingImports]

    frames = video_frames(video, [(a + b) / 2 / sr for a, b in units])
    model = m._model  # pyright: ignore[reportPossiblyUnbound]
    proc = m._duplex().processor  # pyright: ignore[reportPossiblyUnbound]
    emb = []
    with torch.inference_mode():
        for f in frames:
            pf = proc.process_image([f], max_slice_nums=1).to("cuda")
            h = model.get_vision_embedding(pf)[0]
            emb.append(
                torch.nn.functional.normalize(h.float().mean(dim=-2).reshape(-1), dim=0).cpu()
            )
    e = torch.stack(emb).numpy()
    curves["embed"] = np.concatenate([[np.nan], 1 - (e[1:] * e[:-1]).sum(axis=1)])
    m.close()  # pyright: ignore[reportPossiblyUnbound]
    del model, proc, m, emb  # pyright: ignore
    free_gpu()
    np.savez(cache, **curves)

# 4. controls with no model: shot changes (ffmpeg scene score) and loudness change
log = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
     "select='gte(scene,0)',metadata=print:file=-", "-an", "-f", "null", "-"],
    capture_output=True, text=True, check=True,
).stdout  # fmt: skip
pts = [float(x.split("pts_time:")[1].split()[0]) for x in log.splitlines() if "pts_time:" in x]
scene = [float(x.split("=")[1]) for x in log.splitlines() if "scene_score=" in x]
shot = np.zeros(len(grid))
k = np.searchsorted(grid, np.array(pts[: len(scene)]), side="left")
for i, s in zip(k, scene, strict=True):
    if i < len(grid):
        shot[i] = max(shot[i], s)
curves["shot"] = shot
rms = np.array([10 * np.log10(np.mean(x[a:b] ** 2) + 1e-10) for a, b in units])
curves["loud"] = np.concatenate([[np.nan], np.abs(np.diff(rms))])

# 5. the dialogue's bits from a text model (plain next-token prediction)
reader = Reader()
texts = [w.text for w in words]
bits = np.zeros(len(texts))
for s in range(0, len(texts), CHUNK):
    pre = " ".join(texts[max(0, s - CONTEXT) : s])
    bits[s : s + CHUNK] = reader.word_bits(pre + " " if pre else "", " ".join(texts[s : s + CHUNK]))
curves["text"] = per_second(words, list(bits), grid)

np.savez(out / "curves.npz", t=grid, **curves)
(out / "words.json").write_text(
    json.dumps([asdict(w) | {"bits": float(b)} for w, b in zip(words, bits, strict=True)])
)
print("wrote", out)
