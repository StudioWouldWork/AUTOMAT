"""Run on the GPU box after changing the pinned revision or transformers: checks the remote code.

    uv run --extra gpu python scripts/probe_minicpm.py [model_id [revision]]

It loads the model the way the backend does (language model in 8-bit, audio encoder in bf16),
lists its top-level submodules, checks that a text forward pass returns logits, prints the
signatures of the methods that take audio, and makes an audio-mode trace (measure: speak) of 6 s of
synthetic sound: a tone, noise from 3 s, silence from 5 s.
"""

import inspect
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from automat.surprise import Clip
from automat.surprise.minicpm import MINICPM_REPO, MINICPM_REVISION, MiniCPMo

model_id = sys.argv[1] if len(sys.argv) > 1 else MINICPM_REPO
revision = sys.argv[2] if len(sys.argv) > 2 else MINICPM_REVISION
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
print("model", model_id, "revision", revision)
backend = MiniCPMo(model_id=model_id, revision=revision, mode="audio", measure="speak")
backend._load()
model, tok = backend._model, backend._tokenizer
print("class", type(model).__name__)
print("memory GB", round(torch.cuda.memory_allocated() / 1e9, 2))
for name, child in model.named_children():
    print(f"  child {name}: {type(child).__name__}")
for name in ("forward", "get_audio_embedding", "get_omni_embedding", "chat", "streaming_prefill"):
    fn = getattr(model, name, None)
    if fn is not None:
        print(f"  {name}{inspect.signature(fn)}")

ids = tok("DANA: welcome back to the show.", return_tensors="pt").input_ids.to("cuda")
with torch.inference_mode():
    out = backend._lm(input_ids=ids)
print(f"language model {type(backend._lm).__name__}, logits {tuple(out.logits.shape)}")

sr = 16_000
t = np.arange(6 * sr) / sr
x = 0.3 * np.sin(2 * np.pi * 440 * t)
x[3 * sr : 5 * sr] = np.random.default_rng(0).normal(0, 0.3, 2 * sr)
x[5 * sr :] = 0.0
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "probe.wav"
    sf.write(path, x, sr)
    trace = backend.trace(Clip("probe", audio=path))
print("audio trace", trace.model, len(trace.t), "units")
for ti, vi in zip(trace.t, trace.value, strict=True):
    print(f"  {ti:4.1f}s {vi:8.3f} bits")
