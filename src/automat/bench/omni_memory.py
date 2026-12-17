"""Memory across modalities: is a second of kept audio worth more or less than its words?

The same two-session carry-over test as `automat.bench.carryover`, with MiniCPM-o's language
model reading the memory and part B. The memory is the same stretch of part A, kept as audio
(about 10 tokens per second) or as its transcript (about 3 to 4 tokens per second of speech).
Part B is always text. Three questions:

- **Cost**: bits saved on part B per memory token, as well as per memory.
- **Horizon**: bits saved on carried words near the start of part B against words further on.
- **Plain prediction at equal cost**: the most recent transcript of A cut to the same number of
  tokens as the audio memory. That is what a sliding window of next-token prediction would hold
  for the price. A kept modality has to beat it to earn its tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from automat.bench.carryover import _WORD

Part = str | NDArray[np.float32] | Any  # text, 16 kHz audio, or a PIL image (a video frame)


class OmniReader:
    """MiniCPM-o (8-bit) scoring a text continuation after mixed text, audio and image memory."""

    def __init__(self) -> None:
        from transformers import AutoProcessor  # pyright: ignore

        from automat.surprise.minicpm import (
            MINICPM_REPO,
            MINICPM_REVISION,
            MiniCPMo,
            skip_unused_remote_imports,
        )

        m = MiniCPMo(mode="audio")
        m._load()  # pyright: ignore[reportPrivateUsage]
        self.model: Any = m._model  # pyright: ignore[reportPrivateUsage]
        self.tok: Any = m._tokenizer  # pyright: ignore[reportPrivateUsage]
        with skip_unused_remote_imports():
            self.proc: Any = AutoProcessor.from_pretrained(
                MINICPM_REPO, revision=MINICPM_REVISION, trust_remote_code=True
            )
        self.proc.tokenizer = self.tok

    def word_bits(
        self, parts: Sequence[Part], text: str, past: Any = None
    ) -> tuple[NDArray[np.float64], int]:
        """(bits for each whitespace word of `text` read after `parts`, tokens the parts took).

        `past` = (cache, n_kept, next_position) puts the model's own cached state in front of
        everything: `n_kept` tokens kept from earlier reading, at their original positions, with
        the prompt numbered on from `next_position` (see `state_slices`). The token count returned
        then includes the kept tokens."""
        import torch  # pyright: ignore[reportMissingImports]

        cur: list[str] = []
        audios: list[NDArray[np.float32]] = []
        images: list[Any] = []
        for p in parts:
            if isinstance(p, np.ndarray):
                audios.append(p.astype(np.float32))
                cur.append("<audio>./</audio>")
            elif isinstance(p, str):
                cur.append(p)
            else:  # an image: one 64-token slice (max_slice_nums=1), as the duplex loop sees it
                images.append(p)
                cur.append("<image>./</image>")
        cur.append(text)
        # Plain text, no chat turn: inside a user turn, MiniCPM-o's language model found part B
        # *harder* to predict after the whole of part A (4.8 to 5.6 bits per token on Pie Man),
        # while as plain text it is easier (3.9 to 3.4), as for any language model.
        prompt = "\n".join(cur)
        inputs = self.proc(
            [prompt],
            [images],
            [audios],
            [[0] * len(audios)],
            return_tensors="pt",
            max_length=32768,
            max_slice_nums=1,
        ).to(self.model.device)
        inputs.pop("image_sizes", None)
        ids = inputs["input_ids"][0]
        data = dict(inputs)
        dev = self.model.device
        kw: dict[str, Any] = {}
        n_kept, pos0 = 0, 0
        if past is not None:
            cache, n_kept, pos0 = past
            kw = {
                "past_key_values": cache,
                "attention_mask": torch.ones((1, n_kept + len(ids)), dtype=torch.long, device=dev),
                "cache_position": torch.arange(n_kept, n_kept + len(ids), device=dev),
            }
        data["position_ids"] = torch.arange(pos0, pos0 + len(ids), device=dev)[None]
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        tb = list(enc["input_ids"])
        n = len(ids)
        start = next(
            (n - k - len(tb) for k in range(8) if ids[n - k - len(tb) : n - k].tolist() == tb),
            None,
        )
        if start is None:
            raise RuntimeError("could not find the continuation's tokens in the prompt")
        keep = n - start + 1  # logits only for the continuation: the full vocab x a long audio
        with torch.inference_mode():  # memory would not fit in 16 GB
            logits = self.model.forward(data, logits_to_keep=keep, **kw).logits[0].float()
            lp = torch.log_softmax(logits[: len(tb)], -1)  # logits[j] predicts token start + j
            lp = lp.gather(1, ids[start : start + len(tb), None])[:, 0].cpu().numpy()
        bits = -lp / np.log(2)
        spans = [(m.start(), m.end()) for m in _WORD.finditer(text)]
        starts = np.array([s for s, _ in spans])
        out = np.zeros(len(spans))
        for t, (a, b) in enumerate(enc["offset_mapping"]):
            if b <= a:
                continue
            k = int(np.searchsorted(starts, a, side="right")) - 1
            if k < 0 or a >= spans[k][1]:
                k += 1
            if 0 <= k < len(spans):
                out[k] += bits[t]
        # tokens the memory took: everything before the continuation, minus the empty-note prompt
        return out, int(start) + n_kept

    def session_state(self, text: str, pos0: int) -> tuple[Any, list[tuple[int, int]], int]:
        """Read `text` (plain) at positions pos0.., keeping the cache on the CPU. Returns the
        cache as (keys, values) per layer, each word's token range, and the token count."""
        import torch  # pyright: ignore[reportMissingImports]

        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        spans = [(m.start(), m.end()) for m in _WORD.finditer(text)]
        word_tok: list[tuple[int, int]] = []
        t = 0
        for a, b in spans:
            while t < len(ids) and enc["offset_mapping"][t][1] <= a:
                t += 1
            t0 = t
            while t < len(ids) and enc["offset_mapping"][t][0] < b:
                t += 1
            word_tok.append((t0, max(t, t0 + 1)))
        dev = self.model.device
        lm = self.model.llm
        with torch.inference_mode():
            x = torch.tensor([ids], device=dev)
            out = lm.model(
                input_ids=x,
                position_ids=torch.arange(pos0, pos0 + len(ids), device=dev)[None],
                use_cache=True,
            )
            cache = out.past_key_values
            kv = [
                (cache.key_cache[i].cpu(), cache.value_cache[i].cpu())
                for i in range(len(cache.key_cache))
            ]
        return kv, word_tok, len(ids)

    def close(self) -> None:
        from automat.surprise.text_lm import free_gpu

        self.model = None
        free_gpu()


def state_slices(kv_list: Sequence[tuple[Any, Sequence[int]]], device: str = "cuda") -> Any:
    """A cache made of the chosen token indices of several session caches (in that order), at
    the positions they were read at."""
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import DynamicCache  # pyright: ignore

    layers = []
    for layer in range(len(kv_list[0][0])):
        ks, vs = [], []
        for kv, idx in kv_list:
            sel = torch.tensor(list(idx))
            ks.append(kv[layer][0][:, :, sel])
            vs.append(kv[layer][1][:, :, sel])
        layers.append((torch.cat(ks, 2).to(device), torch.cat(vs, 2).to(device)))
    return DynamicCache.from_legacy_cache(tuple(layers))


@dataclass(frozen=True)
class OmniScore:
    story: str
    split: float
    condition: str
    seconds: float  # of part A kept
    tokens: int  # memory tokens, over the empty note
    gain_carried: float  # bits saved per carried word, against no memory
    gain_near: float  # ... carried words in the first `NEAR` words of part B
    gain_far: float  # ... carried words after them
    gain_other: float


NEAR = 200
