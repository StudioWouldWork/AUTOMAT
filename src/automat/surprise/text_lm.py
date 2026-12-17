"""Per-token surprisal from any causal language model, placed on the clip's time axis.

The transcript (the common format) is laid out as text, one line per utterance with the speaker
in front. Each token's surprisal is -log2 p(token | everything before it), computed in sliding
windows so long sessions fit. Tokens get times through their character offsets: a token belongs
to the word it starts in, and words carry times (from the source, or spread evenly over the line).

The alignment and windowing are plain Python and tested on the CPU; only `CausalLM.trace` needs
torch and transformers (the `gpu` extra).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from automat.data.corpus import Session
from automat.surprise.base import Clip, Modality, Trace

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class WordSpan:
    start: int  # character offsets into the laid-out text
    end: int
    t_start: float
    t_end: float
    text: str


def layout(session: Session, *, speakers: bool = True) -> tuple[str, list[WordSpan]]:
    """The session as text, and where each spoken word sits in it, with its time.

    Speaker names are context, not speech: they get no WordSpan, so their tokens get no time and
    are dropped from the trace (they still condition what follows).
    """
    parts: list[str] = []
    spans: list[WordSpan] = []
    pos = 0
    lines = session.lines
    for i, line in enumerate(lines):
        prefix = f"{line.speaker}: " if speakers else ""
        parts.append(prefix)
        pos += len(prefix)
        words = list(_WORD.finditer(line.text))
        if line.words and len(line.words) == len(words):
            times = [(w.t_start, w.t_end) for w in line.words]
        else:
            end = line.t_end
            if end is None:
                end = (
                    lines[i + 1].t_start if i + 1 < len(lines) else line.t_start + 0.3 * len(words)
                )
            edges = np.linspace(line.t_start, max(end, line.t_start), len(words) + 1)
            times = [(float(edges[k]), float(edges[k + 1])) for k in range(len(words))]
        for m, (t0, t1) in zip(words, times, strict=True):
            spans.append(WordSpan(pos + m.start(), pos + m.end(), t0, t1, m.group()))
        parts.append(line.text + "\n")
        pos += len(line.text) + 1
    return "".join(parts), spans


def token_words(offsets: Sequence[tuple[int, int]], spans: Sequence[WordSpan]) -> list[int]:
    """For each token, the index of the word it starts in, or -1 (speaker names, newlines)."""
    starts = np.array([s.start for s in spans])
    ends = np.array([s.end for s in spans])
    out: list[int] = []
    for a, b in offsets:
        if b <= a:
            out.append(-1)
            continue
        # tokenizers often fold the leading space into the token: skip it
        k = int(np.searchsorted(starts, a, side="right")) - 1
        if k >= 0 and a < ends[k]:
            out.append(k)
        elif k + 1 < len(spans) and starts[k + 1] < b:
            out.append(k + 1)
        else:
            out.append(-1)
    return out


def windows(n: int, max_context: int, stride: int) -> list[tuple[int, int, int]]:
    """Sliding windows (start, end, first scored token) covering n tokens.

    Every token from 1 on is scored exactly once, with at least `max_context - stride` tokens of
    context once the text is longer than one window. Token 0 has no context and is never scored.
    `stride` must be below `max_context`, so every scored token has at least one before it.
    """
    if not 0 < stride < max_context:
        raise ValueError("need 0 < stride < max_context")
    out = []
    scored = 1
    while scored < n:
        end = min(n, scored + stride)
        start = max(0, end - max_context)
        out.append((start, end, scored))
        scored = end
    return out


def bits_from_logprobs(logprobs: NDArray[np.floating]) -> NDArray[np.float64]:
    """Natural-log probabilities of the observed tokens, to bits of surprisal."""
    return -np.asarray(logprobs, dtype=np.float64) / math.log(2)


ScoreFn = Callable[[list[int]], NDArray[np.floating]]
"""Takes token IDs of one window; returns log p(token_i | tokens before i) for i = 1..len-1."""


def surprisal(ids: list[int], score: ScoreFn, max_context: int, stride: int) -> NDArray[np.float64]:
    """Bits per token for the whole sequence; token 0 is NaN (nothing to condition on)."""
    out = np.full(len(ids), np.nan)
    for start, end, first in windows(len(ids), max_context, stride):
        lp = np.asarray(score(ids[start:end]), dtype=np.float64)  # covers tokens start+1 .. end-1
        out[first:end] = bits_from_logprobs(lp[first - start - 1 :])
    return out


def to_trace(
    clip_id: str,
    model: str,
    version: str,
    modality: Modality,
    bits: NDArray[np.float64],
    tokens: list[str],
    words: list[int],
    spans: Sequence[WordSpan],
    per: Literal["token", "word"],
) -> Trace:
    keep = [i for i, w in enumerate(words) if w >= 0 and not math.isnan(bits[i])]
    if per == "token":
        t = np.array([spans[words[i]].t_start for i in keep])
        return Trace(
            clip_id, model, version, modality, "bits", t, bits[keep], [tokens[i] for i in keep]
        )
    total: dict[int, float] = {}
    for i in keep:
        total[words[i]] = total.get(words[i], 0.0) + float(bits[i])
    order = sorted(total)
    return Trace(
        clip_id,
        model,
        version,
        modality,
        "bits",
        np.array([spans[w].t_start for w in order]),
        np.array([total[w] for w in order]),
        [spans[w].text for w in order],
    )


def _model_label(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.split("/")[-1]).strip("-").lower()


def free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch  # pyright: ignore[reportMissingImports]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


@dataclass
class CausalLM:
    """Any Hugging Face causal LM, text only. Needs the `gpu` extra.

    A good first control is Qwen/Qwen3-8B: it is MiniCPM-o 4.5's own language backbone, so the
    difference between the two traces is what MiniCPM-o's omni training adds.
    """

    model_id: str = "Qwen/Qwen3-8B"
    revision: str = "main"
    device: str = "cuda"
    dtype: str = "bfloat16"
    quantize: Literal["8bit", "4bit", "none"] = "none"  # 8bit fits Qwen3-8B on a 16 GB card
    max_context: int = 4096
    stride: int = 2048
    per: Literal["token", "word"] = "word"
    speakers: bool = True
    load_kwargs: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    version: str = ""
    modality: Modality = "text"

    def __post_init__(self) -> None:
        quant = {"8bit": "-int8", "4bit": "-nf4", "none": ""}[self.quantize]
        self.name = self.name or _model_label(self.model_id) + quant
        self.version = self.version or self.revision
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> tuple[Any, Any]:
        if self._model is None:
            import torch  # pyright: ignore[reportMissingImports]
            from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
            kwargs = dict(self.load_kwargs)
            if self.quantize != "none":
                from transformers import BitsAndBytesConfig  # pyright: ignore[reportMissingImports]

                kwargs.setdefault(
                    "quantization_config",
                    BitsAndBytesConfig(
                        load_in_8bit=self.quantize == "8bit",
                        load_in_4bit=self.quantize == "4bit",
                        bnb_4bit_compute_dtype=getattr(torch, self.dtype),
                    ),
                )
                kwargs.setdefault("device_map", {"": self.device})
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                revision=self.revision,
                torch_dtype=getattr(torch, self.dtype),
                **kwargs,
            )
            if self.quantize == "none":
                model = model.to(self.device)
            self._model = model.eval()
        return self._model, self._tokenizer

    def close(self) -> None:
        """Release the model's GPU memory (the bench calls this after each backend)."""
        self._model = self._tokenizer = None
        free_gpu()

    def score_fn(self, model: Any) -> ScoreFn:
        import torch  # pyright: ignore[reportMissingImports]

        def score(ids: list[int]) -> NDArray[np.floating]:
            with torch.inference_mode():
                x = torch.tensor([ids], device=self.device)
                logits = model(input_ids=x).logits[0, :-1].float()
                lp = torch.log_softmax(logits, dim=-1)
                picked = lp.gather(1, x[0, 1:, None])[:, 0]
            return picked.cpu().numpy()

        return score

    def trace(self, clip: Clip) -> Trace:
        if clip.session is None:
            raise ValueError(f"clip {clip.id} has no transcript; text models need one")
        model, tok = self._load()
        return self.trace_with(clip, tok, self.score_fn(model))

    def trace_with(self, clip: Clip, tokenizer: Any, score: ScoreFn) -> Trace:
        """The model-free part, so it can be tested with any tokenizer and a fake scorer."""
        assert clip.session is not None
        text, spans = layout(clip.session, speakers=self.speakers)
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = list(enc["input_ids"])
        bos = getattr(tokenizer, "bos_token_id", None)
        offsets = [tuple(o) for o in enc["offset_mapping"]]
        if bos is not None:
            ids = [bos, *ids]
            offsets = [(0, 0), *offsets]
        bits = surprisal(ids, score, self.max_context, self.stride)
        tokens = [str(t) for t in tokenizer.convert_ids_to_tokens(ids)]
        return to_trace(
            clip.id,
            self.name,
            self.version,
            self.modality,
            bits,
            tokens,
            token_words(offsets, spans),
            spans,
            self.per,
        )
