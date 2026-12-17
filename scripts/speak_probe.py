"""What does MiniCPM-o say when it wants to speak? Let it talk instead of forcing it to listen.

    uv run python scripts/speak_probe.py OUT.json NAME AUDIO [--video VIDEO] [--peaks N]

Two probes on one clip (audio mode, or omni mode with --video):

- `free`: the duplex loop as shipped, nothing forced: the model listens or speaks each second
  as it chooses (sampling at the shipped settings), and everything it says is logged with its
  time.
- `peaks`: at the N seconds with the highest log P(speak) / P(listen) under forced listening, a
  fresh session hears the 60 s before (forced to listen), then is made to start speaking at
  that second (only the first token is forced) and talks greedily while it keeps hearing the
  clip, until its turn ends or 8 s pass.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from automat.surprise.audio import load_mono
from automat.surprise.base import Clip
from automat.surprise.minicpm import SAMPLE_RATE, MiniCPMo, duplex_units, video_frames
from automat.surprise.text_lm import free_gpu

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("name")
ap.add_argument("audio", type=Path)
ap.add_argument("--video", type=Path)
ap.add_argument("--peaks", type=int, default=10)
ap.add_argument("--free-seconds", type=float, default=420)
ap.add_argument("--context", type=float, default=60)
ap.add_argument("--speak-units", type=int, default=8)
ap.add_argument("--skip-free", action="store_true")
ap.add_argument("--system-prompt", default="Streaming Omni Conversation.")
ap.add_argument("--peaks-from", type=Path, help="reuse the peak times of an earlier OUT.json")
args = ap.parse_args()

import torch  # pyright: ignore[reportMissingImports]  # noqa: E402

mode = "omni" if args.video else "audio"
m = MiniCPMo(mode=mode, measure="speak", system_prompt=args.system_prompt)
m._load()  # pyright: ignore[reportPrivateUsage]
x, sr = load_mono(args.audio, SAMPLE_RATE)
x = x.astype(np.float32)
units = duplex_units(len(x), sr)
frames = video_frames(args.video, [(a + b) / 2 / sr for a, b in units]) if args.video else []
tok = m._tokenizer  # pyright: ignore[reportPrivateUsage]


def feed(duplex, k: int) -> None:
    a, b = units[k]
    r = duplex.streaming_prefill(audio_waveform=x[a:b], frame_list=[frames[k]] if frames else None)
    if not r["success"]:
        raise RuntimeError(r)


out: dict[str, object] = {"name": args.name, "mode": mode, "system_prompt": args.system_prompt}

# free run
said: list[dict[str, object]] = []
if not args.skip_free:
    duplex = m._duplex()  # pyright: ignore[reportPrivateUsage]
    duplex.force_listen_count = 0
    with torch.inference_mode():
        for k in range(len(units)):
            if units[k][1] / sr > args.free_seconds:
                break
            feed(duplex, k)
            r = duplex.streaming_generate()
            if r.get("text"):
                said.append({"t": round(units[k][1] / sr, 2), "text": r["text"]})
    out["free"] = said
    print(f"free run: spoke in {len(said)} of {k} s")
    for line in said:
        print(f"  free {line['t']} s: {line['text']}", flush=True)
    del duplex
    free_gpu()

# speak curve under forced listening, then the peaks
ts, vals = m.duplex_values(Clip(id=args.name, audio=args.audio, video=args.video))
speak = vals["speak"]
order, peaks = np.argsort(-speak), []
for i in order:
    if all(abs(ts[i] - p) > 10 for p in peaks):
        peaks.append(float(ts[i]))
    if len(peaks) == args.peaks:
        break
if args.peaks_from:
    peaks = [float(x["t"]) for x in json.loads(args.peaks_from.read_text())["peaks"]]
samples = []
for p in sorted(peaks):
    k_peak = int(np.argmin([abs(b / sr - p) for _, b in units]))
    k0 = max(0, k_peak - int(args.context))
    d = m._duplex()  # pyright: ignore[reportPrivateUsage]
    parts = []
    with torch.inference_mode():
        for k in range(k0, k_peak):
            feed(d, k)
            d.streaming_generate()  # forced listen
        # From the peak on, nothing is forced except the first token, which is <|speak|>; the
        # model keeps hearing the clip second by second while it talks, as in a live session.
        d.force_listen_count = 0
        orig, first = d.decoder.decode, [True]

        def decode(*a, _orig=orig, _first=first, _d=d, **kw):
            if _first[0]:
                _first[0] = False
                return torch.tensor([_d.speak_token_id], dtype=torch.long, device=_d.device)
            return _orig(*a, **kw)

        d.decoder.decode = decode
        for k in range(k_peak, min(k_peak + args.speak_units, len(units))):
            feed(d, k)
            r = d.streaming_generate(decode_mode="greedy")
            parts.append(r.get("text", ""))
            if r.get("end_of_turn") or (k > k_peak and r.get("is_listen")):
                break
    text = "".join(parts).strip()
    bits = float(speak[int(np.argmin(np.abs(ts - p)))])
    samples.append({"t": round(p, 2), "speak_bits": round(bits, 2), "text": text})
    print(f"{p:7.1f} s ({bits:+.1f} bits): {text}", flush=True)
    del d, decode  # each session holds its own cache of the clip (frames are big)
    free_gpu()
out["peaks"] = samples
out["speak_mean"] = float(np.mean(speak)) if not math.isnan(float(np.mean(speak))) else None
args.out.write_text(json.dumps(out, indent=1))
