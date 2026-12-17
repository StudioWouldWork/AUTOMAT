"""Hugging Face chat models as dialogue agents. Needs the `gpu` extra (torch, transformers).

The model-free parts (rendering a view through the chat template, finding a message's tokens,
cleaning a reply) are plain functions so they can be tested with a fake tokenizer on the CPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from automat.dialogue.loop import Msg
from automat.surprise.text_lm import ScoreFn, surprisal

_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)


def render(tokenizer: Any, view: list[Msg], generation_prompt: bool) -> str:
    """The view as the model's own chat-formatted text.

    Templates that refuse a system role get it folded into the first user turn. Qwen3's thinking
    is turned off (`enable_thinking`); other templates ignore the flag.
    """
    msgs = [{"role": m.role, "content": m.content} for m in view]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=generation_prompt, enable_thinking=False
        )
    except Exception:
        if not msgs or msgs[0]["role"] != "system":
            raise
        system, rest = msgs[0]["content"], msgs[1:]
        if rest and rest[0]["role"] == "user":
            rest[0] = {"role": "user", "content": f"{system}\n\n{rest[0]['content']}"}
        else:
            rest = [{"role": "user", "content": system}, *rest]
        return tokenizer.apply_chat_template(
            rest, tokenize=False, add_generation_prompt=generation_prompt, enable_thinking=False
        )


def message_bits(
    tokenizer: Any,
    score: ScoreFn,
    view: list[Msg],
    message: str,
    max_context: int = 4096,
    stride: int = 2048,
) -> NDArray[np.float64]:
    """Bits for each token of `message`, heard as a user turn appended to `view`.

    The whole formatted conversation is scored, and the tokens that start inside the message's
    span are kept. The span is the last place the message appears in the formatted text.
    """
    text = render(tokenizer, [*view, Msg("user", message)], generation_prompt=False)
    start = text.rfind(message)
    if start < 0:
        raise ValueError("the chat template changed the message; cannot find its tokens")
    end = start + len(message)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = list(enc["input_ids"])
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    bos = getattr(tokenizer, "bos_token_id", None)
    bos_text = getattr(tokenizer, "bos_token", None) or ""
    has_bos = bool(bos_text) and text.startswith(bos_text)
    if bos is not None and (not ids or ids[0] != bos) and not has_bos:
        ids, offsets = [bos, *ids], [(0, 0), *offsets]
    bits = surprisal(ids, score, max_context, stride)
    keep = [i for i, (a, b) in enumerate(offsets) if b > a and start <= a < end]
    return bits[keep]


def clean_reply(text: str, max_chars: int = 600) -> str:
    """Drop any thinking block, strip, and cut a reply that ran out of tokens at a sentence end."""
    text = _THINK.sub("", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars]
    if text and text[-1] not in ".!?\"')":
        cut = max(text.rfind(p) for p in ".!?")
        if cut >= 0.4 * len(text):
            text = text[: cut + 1]
    return text


_LOADED: dict[tuple[str, str, str], tuple[Any, Any]] = {}


@dataclass
class HFChatAgent:
    """A Hugging Face chat model that talks and listens. Loaded once per model id and shared."""

    model_id: str
    name: str = ""
    temperature: float = 0.7  # 0: greedy
    top_p: float = 0.95
    max_new_tokens: int = 96
    device: str = "cuda"
    dtype: str = "bfloat16"
    quantize: Literal["8bit", "4bit", "none"] = "none"
    max_context: int = 4096
    load_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = self.name or self.model_id.split("/")[-1]

    def _load(self) -> tuple[Any, Any]:
        key = (self.model_id, self.dtype, self.quantize)
        if key not in _LOADED:
            import torch  # pyright: ignore[reportMissingImports]
            from transformers import (  # pyright: ignore[reportMissingImports]
                AutoModelForCausalLM,
                AutoTokenizer,
            )

            tok = AutoTokenizer.from_pretrained(self.model_id)
            kwargs = dict(self.load_kwargs)
            if self.quantize != "none":
                from transformers import BitsAndBytesConfig  # pyright: ignore[reportMissingImports]

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=self.quantize == "8bit",
                    load_in_4bit=self.quantize == "4bit",
                    bnb_4bit_compute_dtype=getattr(torch, self.dtype),
                )
                kwargs["device_map"] = {"": self.device}
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=getattr(torch, self.dtype), **kwargs
            )
            if self.quantize == "none":
                model = model.to(self.device)
            _LOADED[key] = (model.eval(), tok)
        return _LOADED[key]

    def _score(self, model: Any) -> ScoreFn:
        import torch  # pyright: ignore[reportMissingImports]

        def score(ids: list[int]) -> NDArray[np.floating]:
            with torch.inference_mode():
                x = torch.tensor([ids], device=self.device)
                lp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), dim=-1)
                return lp.gather(1, x[0, 1:, None])[:, 0].cpu().numpy()

        return score

    def reply(self, view: list[Msg]) -> str:
        import torch  # pyright: ignore[reportMissingImports]

        model, tok = self._load()
        prompt = render(tok, view, generation_prompt=True)
        x = tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        sample = self.temperature > 0
        with torch.inference_mode():
            out = model.generate(
                **x,
                max_new_tokens=self.max_new_tokens,
                do_sample=sample,
                temperature=self.temperature if sample else None,
                top_p=self.top_p if sample else None,
                top_k=None,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new = out[0, x["input_ids"].shape[1] :]
        return clean_reply(tok.decode(new, skip_special_tokens=True))

    def surprisal(self, view: list[Msg], message: str) -> NDArray[np.floating]:
        model, tok = self._load()
        return message_bits(
            tok, self._score(model), view, message, self.max_context, self.max_context // 2
        )


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    try:
        import torch  # pyright: ignore[reportMissingImports]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
