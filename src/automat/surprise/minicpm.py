"""MiniCPM-o 4.5 as a surprise source. Needs the `gpu` extra.

Four modes:

- "text" scores the transcript with MiniCPM-o's language model (a Qwen3-8B), per word, like
  `causal-lm`. The difference between the two traces is what omni training did to the backbone.
- "audio" listens to the clip with no transcript and reports one value per second of sound, on
  the clip's own clock. That is the audio curve for the cross-modal boundary experiment (step 1b).
- "video" watches the clip's picture with no sound, one frame per 1 s unit (the frame at the middle
  of the unit), through the same duplex loop. "omni" feeds that frame and the unit's sound together,
  as the model was trained to take a live camera and microphone.

How audio mode works. MiniCPM-o 4.5 was trained for full-duplex conversation: it hears audio in
1 s units, and after each unit it predicts whether to keep listening (`<|listen|>`) or start
speaking (`<|speak|>`). That prediction is a trained output at a known moment, so audio mode runs
the model's own duplex loop over the clip (the remote code's `MiniCPMODuplex`), always makes it
listen, and reads its next-token distribution p_k after each unit k. The value, in bits:

- `measure: kl` (default): KL(p_k || p_{k-1}), how far that second moved the model's prediction
  (Bayesian surprise).
- `measure: speak`: log2 P(speak) / P(listen), how much the model wants to respond. It rises when
  something lands, and when sound stops.
- `measure: entropy`: the entropy of p_k.

Each value is stamped at the end of its unit, the moment the model has heard up to. The first unit
is 1.035 s, the rest 1 s; a partial unit at the end of the clip is dropped rather than padded,
because padding is silence and silence makes the model want to speak.

Why not finer than 1 s. The audio encoder makes one embedding per 0.1 s, but it attends both ways
inside each 1 s chunk, and the language model was never trained to predict anything at those
positions. Reading its distribution there (tried first) gives near-certain newlines broken by
attention-sink rows, not surprise.

Long clips use the model's own sliding window over the language model's context ("basic": cut
back to 6000 tokens when it reaches 8000, about 10 minutes of audio). The audio encoder's own cache
resets every 30 s, as in the official streaming code.

Weights: the official int4 build (openbmb/MiniCPM-o-4_5-GPTQ) needs gptqmodel or auto-gptq, which
compile CUDA kernels against one torch version and do not install cleanly next to a current torch.
So the default is the full checkpoint with the language model in 8-bit through bitsandbytes (about
10 GB on the card); the audio encoder stays in bf16.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from automat.surprise.base import Clip, Modality, Trace
from automat.surprise.text_lm import CausalLM, free_gpu

LM_ATTRIBUTES = ("llm", "language_model", "model")

# The remote code runs on our machines, so it is pinned to a reviewed commit of the model repo.
# Change it deliberately, after reading what changed upstream.
MINICPM_REPO = "openbmb/MiniCPM-o-4_5"
MINICPM_REVISION = "fb09628e98b1f55d8d5b863e0eccfcdd11bff499"

SAMPLE_RATE = 16_000
FIRST_CHUNK_MS = 1035  # the duplex loop's units (MiniCPMODuplex defaults)
CHUNK_MS = 1000

# Modules kept in bf16 when the language model is quantized: the audio and vision towers, their
# projections, and the output head (whose logits we read).
UNQUANTIZED = [
    "apm",
    "audio_projection_layer",
    "audio_avg_pooler",
    "vpm",
    "resampler",
    "tts",
    "lm_head",
]

# Imports in the remote code that only serve inputs we never pass. transformers refuses to load a
# model whose code imports a missing package, even inside a function. `minicpmo` comes from
# `minicpmo-utils`, which pins old librosa, pillow and moviepy; the remote code imports it only to
# split video files into frames and audio.
UNUSED_REMOTE_IMPORTS = frozenset({"minicpmo"})


@contextlib.contextmanager
def skip_unused_remote_imports() -> Iterator[None]:
    """While loading, hide UNUSED_REMOTE_IMPORTS from transformers' check for missing packages."""
    from transformers import dynamic_module_utils as dmu  # pyright: ignore[reportMissingImports]

    original = dmu.get_imports

    def get_imports(filename: Any) -> list[str]:
        return [m for m in original(filename) if m not in UNUSED_REMOTE_IMPORTS]

    dmu.get_imports = get_imports
    try:
        yield
    finally:
        dmu.get_imports = original


# Loaded models, shared by backend instances with the same weights that are alive at once.
_LOADED: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}


def find_language_model(model: Any) -> Any:
    for name in LM_ATTRIBUTES:
        lm = getattr(model, name, None)
        if lm is not None and hasattr(lm, "forward") and lm is not model:
            return lm
    raise RuntimeError(
        "could not find MiniCPM-o's language model; run scripts/probe_minicpm.py and add the "
        "attribute it reports to LM_ATTRIBUTES"
    )


def duplex_units(
    n_samples: int, sr: int = SAMPLE_RATE, first_ms: int = FIRST_CHUNK_MS, chunk_ms: int = CHUNK_MS
) -> list[tuple[int, int]]:
    """Sample ranges (start, end) of the whole duplex units in a clip; a partial last unit is
    dropped."""
    out = []
    start, size = 0, first_ms * sr // 1000
    while start + size <= n_samples:
        out.append((start, start + size))
        start, size = start + size, chunk_ms * sr // 1000
    return out


def speak_bits(p_speak: float, p_listen: float) -> float:
    """log2 P(speak) / P(listen), floored so a zero probability stays finite."""
    tiny = 1e-30
    return math.log2(max(p_speak, tiny)) - math.log2(max(p_listen, tiny))


def media_seconds(path: Path) -> float:
    """Duration of a media file, from ffprobe."""
    import subprocess

    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(out.stdout.strip())


def video_frames(path: Path, times: list[float], width: int = 640, fps: int = 10) -> list[Any]:
    """RGB PIL frames of a video nearest the given times (s, ascending), scaled to `width`.

    One ffmpeg pass decodes the video at `fps` frames a second; each time gets the decoded frame
    nearest it, so a frame is at most 1 / (2 fps) s from where it was asked for."""
    import subprocess

    from PIL import Image  # pyright: ignore[reportMissingImports]

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,sample_aspect_ratio", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")  # fmt: skip
    w0, h0 = int(probe[0]), int(probe[1])
    height = int(round(width * h0 / w0 / 2)) * 2
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
         f"fps={fps},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,  # stopping early makes ffmpeg complain of a broken pipe
    )  # fmt: skip
    assert proc.stdout is not None
    size = width * height * 3
    out: list[Any] = []
    k = 0
    while len(out) < len(times):
        raw = proc.stdout.read(size)
        if len(raw) < size:
            break
        t = k / fps  # the fps filter puts frame k at k / fps
        k += 1
        while len(out) < len(times) and abs(t - times[len(out)]) <= 0.5 / fps + 1e-9:
            out.append(Image.frombytes("RGB", (width, height), raw))
    proc.stdout.close()
    proc.kill()
    proc.wait()
    if len(out) < len(times):
        raise RuntimeError(f"{path} ends before {times[len(out)]:.2f} s")
    return out


@dataclass
class MiniCPMo:
    model_id: str = MINICPM_REPO
    revision: str = MINICPM_REVISION
    mode: Literal["text", "audio", "video", "omni"] = "text"
    device: str = "cuda"
    dtype: str = "bfloat16"
    quantize: Literal["8bit", "4bit", "none"] = "8bit"
    # text mode
    max_context: int = 4096
    stride: int = 2048
    per: Literal["token", "word"] = "word"
    # audio mode
    measure: Literal["kl", "speak", "entropy"] = "kl"
    system_prompt: str = "Streaming Omni Conversation."  # the duplex default
    sliding_window: Literal["basic", "off"] = "basic"
    # play the clip this many times in one session (with `gap` s of silence between)
    # and report only the last pass, on the clip's own timeline
    repeat: int = 1
    gap: float = 2.0
    # audio heard before the clip in the same session (the control for `repeat`:
    # as much context, none of it familiar); cut to `preroll_seconds` if set
    preroll: str = ""
    preroll_seconds: float | None = None
    # video and omni modes: frames are scaled to this width before the processor sees them
    frame_width: int = 640
    load_kwargs: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    version: str = ""
    modality: Modality = "audio"

    def __post_init__(self) -> None:
        quant = {"8bit": "int8", "4bit": "nf4", "none": ""}[self.quantize]
        if "gptq" in self.model_id.lower() or "awq" in self.model_id.lower():
            quant = "int4"
        extra = self.measure if self.mode != "text" else ""
        listen = f"listen{self.repeat}" if self.mode != "text" and self.repeat > 1 else ""
        self.name = self.name or "-".join(
            x for x in ("minicpm-o", self.mode, extra, listen, quant) if x
        )
        self.version = self.version or self.revision[:12]
        modalities: dict[str, Modality] = {
            "text": "text",
            "audio": "audio",
            "video": "video",
            "omni": "omni",
        }
        self.modality = modalities[self.mode]
        self._model: Any = None
        self._lm: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        if self._lm is not None:
            return
        key = self._key()
        if key not in _LOADED:
            _LOADED[key] = self._load_new()
        self._model, self._lm, self._tokenizer = _LOADED[key]

    def _load_new(self) -> tuple[Any, Any, Any]:
        import torch  # pyright: ignore[reportMissingImports]
        from transformers import AutoModel, AutoTokenizer  # pyright: ignore[reportMissingImports]

        kwargs: dict[str, Any] = dict(self.load_kwargs)
        quantized = self.quantize != "none" and "gptq" not in self.model_id.lower()
        if quantized:
            from transformers import BitsAndBytesConfig  # pyright: ignore[reportMissingImports]

            kwargs.setdefault(
                "quantization_config",
                BitsAndBytesConfig(
                    load_in_8bit=self.quantize == "8bit",
                    load_in_4bit=self.quantize == "4bit",
                    bnb_4bit_compute_dtype=getattr(torch, self.dtype),
                    llm_int8_skip_modules=UNQUANTIZED,
                ),
            )
            kwargs.setdefault("device_map", {"": self.device})
        with skip_unused_remote_imports():
            model = AutoModel.from_pretrained(
                self.model_id,
                revision=self.revision,
                trust_remote_code=True,
                torch_dtype=getattr(torch, self.dtype),
                init_vision=True,  # small; all modes share one load
                init_audio=True,  # small, and lets text and audio mode share one load
                init_tts=False,
                **kwargs,
            )
            if not quantized:
                model = model.to(self.device)
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, revision=self.revision, trust_remote_code=True
            )
        model = model.eval()
        return model, find_language_model(model), tokenizer

    def close(self) -> None:
        """Release the model's GPU memory (the bench calls this after each backend)."""
        _LOADED.pop(self._key(), None)
        self._model = self._lm = self._tokenizer = None
        free_gpu()

    def _vision(self) -> bool:
        return self.mode in ("video", "omni")

    def _key(self) -> tuple[Any, ...]:
        return (
            self.model_id,
            self.revision,
            self.device,
            self.dtype,
            self.quantize,
        )

    def trace(self, clip: Clip) -> Trace:
        self._load()
        if self.mode != "text":
            return self._trace_audio(clip)
        text = CausalLM(
            model_id=self.model_id,
            device=self.device,
            max_context=self.max_context,
            stride=self.stride,
            per=self.per,
            name=self.name,
            version=self.version,
            modality=self.modality,
        )
        return text.trace_with(clip, self._tokenizer, text.score_fn(self._lm))

    # audio mode

    def _duplex(self) -> Any:
        """A fresh duplex session around the loaded model, without the speech generator."""
        model = self._model
        # as_duplex() loads the speech generator, which audio mode never uses (init_tts=False).
        model.init_tts = lambda *args, **kwargs: None
        with skip_unused_remote_imports():
            duplex = model.as_duplex(
                generate_audio=False,
                force_listen_count=2**62,  # always listen: the clip is not a conversation
                sliding_window_mode=self.sliding_window,
            )
        duplex.prepare(prefix_system_prompt=self.system_prompt)
        return duplex

    def _trace_audio(self, clip: Clip) -> Trace:
        """Audio, video and omni modes: the duplex loop over the clip, one value per unit."""
        ts, values = self.duplex_values(clip)
        return Trace(
            clip.id,
            self.name,
            self.version,
            self.modality,
            "bits",
            ts,
            values[self.measure],
        )

    def duplex_values(self, clip: Clip) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Unit end times (s, on the clip's clock) and every measure ("kl", "speak", "entropy")
        from one pass of the duplex loop."""
        self._load()
        hear = self.mode in ("audio", "omni")
        if hear and clip.audio is None:
            raise ValueError(f"clip {clip.id} has no audio; {self.mode} mode needs it")
        if self._vision() and clip.video is None:
            raise ValueError(f"clip {clip.id} has no video; {self.mode} mode needs it")
        if self._vision() and (self.repeat > 1 or self.preroll):
            raise ValueError("repeat and preroll are audio mode only")
        import torch  # pyright: ignore[reportMissingImports]

        from automat.surprise.audio import load_mono

        sr = SAMPLE_RATE
        if clip.audio is not None:  # video mode still takes its clock from the sound
            x, _ = load_mono(clip.audio, SAMPLE_RATE)
            x32 = x.astype(np.float32) if hear else np.zeros(len(x), dtype=np.float32)
        else:
            assert clip.video is not None
            x32 = np.zeros(int(media_seconds(clip.video) * sr), dtype=np.float32)
        frames: list[Any] = []
        if self._vision():
            assert clip.video is not None
            units = duplex_units(len(x32), sr)
            frames = video_frames(
                clip.video, [(a + b) / 2 / sr for a, b in units], width=self.frame_width
            )
        if self.repeat < 1:
            raise ValueError("repeat must be at least 1")
        silence = np.zeros(int(round(self.gap * sr)), dtype=np.float32)
        passes = [x32]
        if self.preroll:
            pre, _ = load_mono(Path(self.preroll), SAMPLE_RATE)
            if self.preroll_seconds is not None:
                pre = pre[: int(round(self.preroll_seconds * sr))]
            passes = [pre.astype(np.float32), silence, x32]
        for _ in range(self.repeat - 1):
            passes += [silence, x32]
        offset = sum(len(p) for p in passes[:-1])  # samples before the last pass
        x32 = np.concatenate(passes)
        duplex = self._duplex()
        listen, speak = duplex.listen_token_id, duplex.speak_token_id
        ts: list[float] = []
        vs: dict[str, list[float]] = {"kl": [], "speak": [], "entropy": []}
        prev = None
        with torch.inference_mode():
            for k, (start, end) in enumerate(duplex_units(len(x32), sr)):
                result = duplex.streaming_prefill(
                    audio_waveform=x32[start:end] if hear else None,
                    frame_list=[frames[k]] if frames else None,
                )
                if not result["success"]:
                    raise RuntimeError(f"duplex prefill failed at {start / sr:.2f} s: {result}")
                logp = torch.log_softmax(duplex.pending_logits.float().reshape(-1), dim=-1)
                kl = (
                    float((logp.exp() * (logp - prev)).sum() / math.log(2))
                    if prev is not None
                    else math.nan
                )
                prev = logp
                duplex.streaming_generate()  # forced listen: feeds <|listen|> and </unit>
                if not math.isnan(kl) and end > offset:
                    ts.append((end - offset) / sr)
                    vs["kl"].append(kl)
                    vs["speak"].append(
                        speak_bits(float(logp[speak].exp()), float(logp[listen].exp()))
                    )
                    vs["entropy"].append(float(-(logp.exp() * logp).sum() / math.log(2)))
        return np.array(ts), {m: np.array(v) for m, v in vs.items()}
