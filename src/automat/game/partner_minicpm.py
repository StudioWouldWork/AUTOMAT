"""MiniCPM-o 4.5 as the world model on the other end of the channel (partner.py). Needs the
`gpu` extra and about 12.5 GB of GPU memory. Built on the calls the GPU probe showed to work
(runs/minicpm_probe on the local GPU box, transformers 4.51.0, bitsandbytes 0.50.2).

What the probe found, and how it shapes this:

- It reads screen text almost perfectly and knows the game, and its wish to talk (the duplex
  speak/listen step) rises on new and eventful screens and falls on one it has just seen. So it
  speaks unprompted when that wish is above `partner_speak_at`.
- Its button choice carries a strong prior ("right" on 14 of 21 screens, whatever the screen).
  Taken raw, that prior would be handed to AUTOMAT as if it were knowledge. So its answer is
  contrasted with its own running average over the screens it has answered before:
  p(w | screen) / mean p(w), renormalised. What is left is what this screen says to it.
- What it reads (a short transcription) and how surprised it was reading it are logged with
  each message, for us. AUTOMAT gets only the symbol.

Its own surprise, per message: the entropy of its contrasted button distribution, its wish to
talk (bits), and the mean surprisal of its transcription (bits per token).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from automat.game.partner import MSG_DIM, VOCAB, Look, Said
from automat.surprise.minicpm import (
    MINICPM_REPO,
    MINICPM_REVISION,
    UNQUANTIZED,
    skip_unused_remote_imports,
)

ASK = (
    "This is a Game Boy screen. The player has just been stuck for a while. "
    "Which one button should the player press next? Answer with one word: " + ", ".join(VOCAB) + "."
)
READ = "Read out any text on this Game Boy screen, word for word. If there is none, say: none."
DRIVE = (
    "You are playing this Game Boy game. Which one button do you press next? Answer with one "
    "word: " + ", ".join(VOCAB) + "."
)
SYSTEM = "You are watching someone play a Game Boy game. Speak when something worth saying happens."


def to_image(frame: np.ndarray) -> Any:
    """A 144x160 grey frame, upscaled x3 nearest neighbour, as RGB (what the probe showed)."""
    from PIL import Image

    a = np.asarray(frame)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        img = Image.fromarray(a[..., :3])
    else:
        img = Image.fromarray(a.squeeze()).convert("RGB")
    return img.resize((img.width * 3, img.height * 3), Image.Resampling.NEAREST)


class MiniCPMPartner:
    def __init__(
        self, duplex_reset: tuple[int, int] = (60, 150), read_tokens: int = 48, seed: int = 0
    ) -> None:
        import torch  # pyright: ignore[reportMissingImports]
        from transformers import (  # pyright: ignore[reportMissingImports]
            AutoModel,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.torch = torch
        with skip_unused_remote_imports():
            model = AutoModel.from_pretrained(
                MINICPM_REPO,
                revision=MINICPM_REVISION,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                quantization_config=BitsAndBytesConfig(
                    load_in_8bit=True, llm_int8_skip_modules=UNQUANTIZED
                ),
                device_map={"": "cuda"},
                init_vision=True,
                init_audio=True,
                init_tts=False,
            )
            tok = AutoTokenizer.from_pretrained(
                MINICPM_REPO, revision=MINICPM_REVISION, trust_remote_code=True
            )
        model.eval()
        model.prepare_processor(tokenizer=tok)
        self.model, self.tok = model, tok
        self.duplex_reset = duplex_reset
        self.read_tokens = read_tokens
        self._duplex: Any = None
        self._reset_rng = np.random.default_rng(seed + 31337)
        self._reset_at = 0
        self.restarts = 0
        self._prev_lp: Any = None
        self._fed = 0
        self._mean = np.full(len(VOCAB), 1.0 / len(VOCAB))
        self._n = 0
        self._word_ids = [self._first_ids(w) for w in VOCAB]
        self.kl: float | None = None
        self._hidden: Any = None
        self._proj: Any = None
        self._raw = self._mean.copy()

    # -- reading its distribution ------------------------------------------------------------

    def _first_ids(self, w: str) -> list[int]:
        ids = set()
        for v in (w, w.capitalize(), w.upper(), " " + w, " " + w.capitalize(), " " + w.upper()):
            t = self.tok.encode(v, add_special_tokens=False)
            if t:
                ids.add(t[0])
        return sorted(ids)

    def _logits(self, image: Any, question: str, answer: str = "") -> tuple[Any, Any]:
        m = self.model
        prompt = m.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": "<image>./</image>\n" + question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = m.processor(
            [prompt + answer], [[image]], [[]], [[]], return_tensors="pt", max_length=8192
        ).to(m.device)
        inp.pop("image_sizes", None)
        keys = (
            "input_ids",
            "pixel_values",
            "tgt_sizes",
            "image_bound",
            "audio_features",
            "audio_feature_lens",
            "audio_bounds",
            "spk_bounds",
        )
        mi = {k: inp.get(k) for k in keys}
        with self.torch.no_grad():
            emb, _ = m.get_vllm_embedding(mi)
            emb = m.get_omni_embedding(
                mi, input_embeddings=emb, chunk_length=m.config.audio_chunk_length
            )
            out = m.llm(
                inputs_embeds=emb, attention_mask=inp["attention_mask"], output_hidden_states=True
            )
        self._hidden = out.hidden_states[-1][0, -1].float()
        return out.logits[0].float(), inp["input_ids"][0]

    def _message(self) -> np.ndarray:
        """A neural message: its last hidden state as it answered, through a fixed random
        projection to MSG_DIM (it is frozen; AUTOMAT learns its own reading of it)."""
        h = self._hidden
        if self._proj is None:
            g = self.torch.Generator(device="cpu").manual_seed(1729)
            self._proj = (
                self.torch.randn(h.shape[-1], MSG_DIM, generator=g) / math.sqrt(h.shape[-1])
            ).to(h.device)
        v = (h @ self._proj).cpu().numpy().astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def _buttons(self, image: Any, question: str = ASK) -> np.ndarray:
        logits, _ = self._logits(image, question)
        lp = self.torch.log_softmax(logits[-1], dim=-1)
        mass = np.array([float(self.torch.logsumexp(lp[ids], dim=0)) for ids in self._word_ids])
        p = np.exp(mass - mass.max())
        return p / p.sum()

    def _read(self, image: Any) -> tuple[str, float]:
        text = self.model.chat(
            msgs=[{"role": "user", "content": [image, READ]}],
            tokenizer=self.tok,
            max_new_tokens=self.read_tokens,
            do_sample=False,
            enable_thinking=False,
        )
        text = str(text).strip()
        n = len(self.tok.encode(text, add_special_tokens=False))
        if n == 0:
            return text, 0.0
        logits, ids = self._logits(image, READ, text)
        lp = self.torch.log_softmax(logits[-n - 1 : -1], dim=-1)
        got = lp.gather(1, ids[-n:].unsqueeze(1)).squeeze(1)
        return text, float(-got.mean()) / math.log(2)

    # -- the channel ---------------------------------------------------------------------------

    def wants_to_talk(self, frames: list[np.ndarray]) -> float:
        if not frames:
            return -10.0
        if self._duplex is None or self._fed >= self._reset_at:
            # The session's context grows with every screen (its sliding window caps only the
            # audio cache), so it must restart: one session ran out of GPU memory after about
            # 300 looks (deep3 memtest). A fixed restart every 40 looks put a 40-look beat into
            # its surprise that was ours, not the game's (deep2). So the interval is drawn at
            # random each time, and the first look after a restart has no KL.
            lo, hi = self.duplex_reset
            self._reset_at = int(self._reset_rng.integers(lo, hi + 1))
            self.restarts += 1
            self._duplex = None  # let the old session's caches go before building the next
            self.torch.cuda.empty_cache()
            self.model.init_tts = lambda *a, **k: None
            with skip_unused_remote_imports():
                self._duplex = self.model.as_duplex(
                    generate_audio=False, force_listen_count=2**62, sliding_window_mode="basic"
                )
            self._duplex.prepare(prefix_system_prompt=SYSTEM)
            self._fed = 0
            self._prev_lp = None
        d = self._duplex
        d.streaming_prefill(
            frame_list=[to_image(frames[-1])], audio_waveform=np.zeros(16000, np.float32)
        )
        self._fed += 1
        lp = self.torch.log_softmax(d.pending_logits.float().reshape(-1), dim=-1)
        # Its own surprise: KL(p_k || p_{k-1}) of the duplex prediction, as in audio mode.
        self.kl = (
            None
            if self._prev_lp is None
            else float((lp.exp() * (lp - self._prev_lp)).sum()) / math.log(2)
        )
        self._prev_lp = lp
        return float(lp[d.speak_token_id] - lp[d.listen_token_id]) / math.log(2)

    def _contrast(self, raw: np.ndarray) -> np.ndarray:
        """Its answer against its own running average, so its standing bias is not passed on."""
        self._n += 1
        self._mean += (raw - self._mean) / self._n
        p = raw / np.maximum(self._mean, 1e-6)
        return p / p.sum()

    def look(self, frames: list[np.ndarray]) -> Look:
        t0 = time.time()
        wants = self.wants_to_talk(frames)
        raw = self._buttons(to_image(frames[-1]))
        p = self._contrast(raw)
        h = float(-(p * np.log2(p + 1e-12)).sum())
        self._raw = raw
        vec = self._message()
        return Look(wants, self.kl, 1 - h / math.log2(len(VOCAB)), p, time.time() - t0, vec)

    def choose(self, frames: list[np.ndarray], notes: list[str]) -> np.ndarray:
        """It plays: its own button distribution for this screen, against its running average
        (so its standing bias is not the policy), with what the filter kept as memory."""
        memory = ""
        if notes:
            memory = "\nWhat surprised you recently, oldest first:\n" + "\n".join(
                f"- {n}" for n in notes
            )
        raw = self._buttons(to_image(frames[-1]), DRIVE + memory)
        return self._contrast(raw)

    def read(self, frames: list[np.ndarray]) -> str:
        text, _ = self._read(to_image(frames[-1]))
        return text

    def answer(self, frames: list[np.ndarray], cry: bool, look: Look | None = None) -> Said:
        t0 = time.time()
        image = to_image(frames[-1])
        if look is not None:
            raw, p = self._raw, look.probs
        else:
            raw = self._buttons(image)
            p = self._contrast(raw)
        text, read_bits = self._read(image)
        word = VOCAB[int(p.argmax())]
        return Said(
            word,
            {w: round(float(v), 4) for w, v in zip(VOCAB, p, strict=True)},
            extra={
                "partner_raw_top": VOCAB[int(raw.argmax())],
                "partner_raw_entropy": round(float(-(raw * np.log2(raw + 1e-12)).sum()), 3),
                "partner_read": text[:120],
                "partner_read_bits": round(read_bits, 3),
                "partner_seconds": round(time.time() - t0, 2),
            },
        )
