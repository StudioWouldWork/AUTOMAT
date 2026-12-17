"""Step 2 memory, in the model: does what it kept from an earlier session lower surprise later?

The design follows Anthropic's "components of agent memory" (2026-11-06). Memory there means
what carries over *between* sessions, not a long context. A note counts as a bet that a later
session will rely on it. So the test runs in two sessions:

1. Session one: the model reads part A of a story and writes memory, under a word budget.
2. Session two: a fresh context holds only that memory, then part B. Surprisal of every word of
   B is read off the same language model.

A memory is worth what it lowers surprise in part B, compared with no memory at all. The words it
should help most are **carried** words. These are content words of B that appeared in A but not
in the last `RECENT` words of B, so the model can only expect them if it remembers A.

Ways of choosing memory, all under the same word budget except `none` and `full`:

- `none`: an empty note (the floor). `full`: all of A word for word (the in-context ceiling).
- `recent`: the last words of A, as a sliding window would keep.
- `emllm`: A cut into episodes where word surprisal exceeds mean + 1 sd of what came before (the
  EM-LLM rule), keeping the most surprising episodes.
- `chunks`: the same number of equal-length pieces, keeping the most surprising. This tests
  whether the boundaries matter, given the same choice by surprise.
- `random`: EM-LLM's episodes chosen at random, which tests whether choosing by surprise matters.
- `notes`: the model writes its own notes about A within the budget. The article found strong
  models do better judging salience themselves than following fixed rules.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from automat.bench.segmentation import emllm_boundaries

RECENT = 100
_WORD = re.compile(r"\S+")
_STOP = set(
    """
    about above after again against also because been before being below between both could
    does doing down during each even ever every from further have having here into just like
    many more most much must never only other over same should some such than that their them
    then there these they this those through under until very want well were what when where
    which while will with would your yours yeah okay know think said says going really thing
    things right little
    """.split()  # noqa: SIM905
)
NOTE_PREFIX = "Notes from an earlier session:\n"
STORY_PREFIX = "\n\nThe story continues:\n"
NOTES_PROMPT = (
    "You have just heard the first part of a story, below. You will hear the rest later, in a "
    "new session, with nothing but your notes. Write notes for yourself, at most {n} words, that "
    "will help you follow and anticipate the rest.\n\n<story>\n{text}\n</story>"
)


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def norm(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def carried_mask(
    a_words: Sequence[str], b_words: Sequence[str], recent: int = RECENT
) -> NDArray[np.bool_]:
    """B words that are content words seen in A and not in the `recent` B words before them."""
    seen_a = {norm(w) for w in a_words}
    out = np.zeros(len(b_words), dtype=bool)
    normed = [norm(w) for w in b_words]
    for i, w in enumerate(normed):
        if len(w) < 4 or w in _STOP or w not in seen_a:
            continue
        if w in set(normed[max(0, i - recent) : i]):
            continue
        out[i] = True
    return out


def episodes_emllm(bits: NDArray[np.float64], min_gap: int = 8) -> list[tuple[int, int]]:
    """Word spans [start, end) cut where EM-LLM's rule fires on per-word surprisal."""
    cuts = [0, *[int(c) for c in emllm_boundaries(bits, min_gap=min_gap)], len(bits)]
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]


def episodes_even(n: int, k: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n, k + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def pick(
    spans: Sequence[tuple[int, int]], score: Sequence[float], budget: int
) -> list[tuple[int, int]]:
    """Spans in order of score (highest first) while they fit the word budget; returned in story
    order. A span longer than the whole budget is cut to its first `budget` words."""
    chosen: list[tuple[int, int]] = []
    used = 0
    for i in np.argsort(-np.asarray(score), kind="stable"):
        a, b = spans[int(i)]
        if used + (b - a) <= budget:
            chosen.append((a, b))
            used += b - a
        elif not chosen and b - a > budget:
            chosen.append((a, a + budget))
            used = budget
    return sorted(chosen)


def render(a_words: Sequence[str], spans: Sequence[tuple[int, int]]) -> str:
    return " ... ".join(" ".join(a_words[a:b]) for a, b in spans)


def choose_memories(
    a_words: Sequence[str], a_bits: NDArray[np.float64], budget: int, seed: int = 0
) -> dict[str, str]:
    """Every budgeted memory but `notes` (which needs the model), keyed by condition."""
    eps = episodes_emllm(a_bits)
    mean = [float(np.nanmean(a_bits[a:b])) for a, b in eps]
    even = episodes_even(len(a_words), len(eps))
    even_mean = [float(np.nanmean(a_bits[a:b])) for a, b in even]
    rng = np.random.default_rng(seed)
    return {
        "recent": " ".join(a_words[-budget:]),
        "emllm": render(a_words, pick(eps, mean, budget)),
        "chunks": render(a_words, pick(even, even_mean, budget)),
        "random": render(a_words, pick(eps, list(rng.random(len(eps))), budget)),
    }


@dataclass(frozen=True)
class CarryScore:
    story: str
    split: float
    budget: int
    condition: str
    memory_words: int
    bits_carried: float  # mean bits per carried word
    bits_other: float
    bits_all: float
    n_carried: int


def summarize(
    story: str,
    split: float,
    budget: int,
    condition: str,
    memory: str,
    b_bits: NDArray[np.float64],
    carried: NDArray[np.bool_],
) -> CarryScore:
    ok = np.isfinite(b_bits)
    return CarryScore(
        story,
        split,
        budget,
        condition,
        len(words(memory)),
        float(b_bits[ok & carried].mean()),
        float(b_bits[ok & ~carried].mean()),
        float(b_bits[ok].mean()),
        int((ok & carried).sum()),
    )


class Reader:
    """A causal LM that scores words after a prefix and writes notes (loaded once)."""

    def __init__(self, model_id: str = "Qwen/Qwen3-8B", quantize: bool = True) -> None:
        import torch  # pyright: ignore[reportMissingImports]
        from transformers import (  # pyright: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw: dict[str, object] = {"device_map": "cuda", "torch_dtype": torch.bfloat16}
        if quantize:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()

    def word_bits(self, prefix: str, text: str) -> NDArray[np.float64]:
        """Bits for each whitespace word of `text`, read after `prefix` (sum over its tokens)."""
        import torch  # pyright: ignore[reportMissingImports]

        full = prefix + text
        enc = self.tok(full, return_offsets_mapping=True, add_special_tokens=False)
        ids = list(enc["input_ids"])
        offsets = enc["offset_mapping"]
        spans = [(m.start() + len(prefix), m.end() + len(prefix)) for m in _WORD.finditer(text)]
        with torch.inference_mode():
            x = torch.tensor([ids], device=self.model.device)
            lp = torch.log_softmax(self.model(input_ids=x).logits[0, :-1].float(), dim=-1)
            picked = lp.gather(1, x[0, 1:, None])[:, 0].cpu().numpy()
        bits = -picked / np.log(2)  # bits[i] is token i + 1
        out = np.zeros(len(spans))
        starts = np.array([s for s, _ in spans])
        for t in range(1, len(ids)):
            a, b = offsets[t]
            if b <= a or a < len(prefix) - 1:
                continue
            k = int(np.searchsorted(starts, a, side="right")) - 1
            if k < 0 or a >= spans[k][1]:  # a token that starts in the space before a word
                k += 1
            if 0 <= k < len(spans):
                out[k] += bits[t - 1]
        return out

    def notes(self, text: str, budget: int) -> str:
        import torch  # pyright: ignore[reportMissingImports]

        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": NOTES_PROMPT.format(n=budget, text=text)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        x = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(
                **x,
                max_new_tokens=int(budget * 2.5) + 20,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        note = self.tok.decode(out[0, x["input_ids"].shape[1] :], skip_special_tokens=True)
        return " ".join(words(note)[:budget])


def run_story(
    reader: Reader,
    story: str,
    sentences: Sequence[str],
    splits: Sequence[float] = (1 / 3, 1 / 2, 2 / 3),
    budgets: Sequence[float] = (0.1, 0.25),
    b_words_max: int = 600,
) -> tuple[list[CarryScore], dict[str, object]]:
    """All conditions for one story. Also returns the memories, for inspection."""
    scores: list[CarryScore] = []
    kept: dict[str, object] = {}
    for split in splits:
        k = int(round(split * len(sentences)))
        a_text = " ".join(sentences[:k])
        a_w = words(a_text)
        b_w = words(" ".join(sentences[k:]))[:b_words_max]
        b_text = " ".join(b_w)
        carried = carried_mask(a_w, b_w)
        a_bits = reader.word_bits("", a_text)
        a_bits[0] = np.nan  # the first word has no context

        todo: list[tuple[str, str, int]] = [("none", "", 0), ("full", a_text, len(a_w))]
        for frac in budgets:
            budget = max(10, int(round(frac * len(a_w))))
            todo += [(c, m, budget) for c, m in choose_memories(a_w, a_bits, budget).items()]
            todo.append(("notes", reader.notes(a_text, budget), budget))
        for cond, memory, budget in todo:
            prefix = NOTE_PREFIX + (memory or "(none)") + STORY_PREFIX
            bits = reader.word_bits(prefix, b_text)
            scores.append(summarize(story, split, budget, cond, memory, bits, carried))
            kept[f"{story}|{split:.2f}|{budget}|{cond}"] = memory
    return scores, kept


def as_dicts(scores: Sequence[CarryScore]) -> list[dict[str, object]]:
    return [asdict(s) for s in scores]


# --- dreaming: which kept episodes actually paid off, and can that be learned? ---------------

FEATURES = ("surprise", "peak", "recency", "names", "recurring", "length")


def episode_features(
    a_words: Sequence[str], a_bits: NDArray[np.float64], eps: Sequence[tuple[int, int]]
) -> NDArray[np.float64]:
    """Per episode: mean and peak surprisal, closeness to the end of A, capitalized words not
    at a sentence start, content words that recur elsewhere in A (what the story keeps coming
    back to), and length."""
    normed = [norm(w) for w in a_words]
    counts: dict[str, int] = {}
    for w in normed:
        if len(w) >= 4 and w not in _STOP:
            counts[w] = counts.get(w, 0) + 1
    rows = []
    for a, b in eps:
        seg = a_bits[a:b]
        names = sum(
            1
            for i in range(a, b)
            if a_words[i][:1].isupper() and i > 0 and not a_words[i - 1].endswith((".", "?", "!"))
        )
        recurring = sum(1 for w in set(normed[a:b]) if counts.get(w, 0) - normed[a:b].count(w) > 0)
        rows.append(
            [
                float(np.nanmean(seg)),
                float(np.nanmax(seg)),
                b / len(a_words),
                names / (b - a),
                recurring / (b - a),
                float(b - a),
            ]
        )
    return np.array(rows)


def episode_values(
    reader: Reader,
    a_words: Sequence[str],
    eps: Sequence[tuple[int, int]],
    b_text: str,
    carried: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Bits saved on part B's carried words, per word of episode, with that episode alone as
    memory (against an empty note)."""
    base = reader.word_bits(NOTE_PREFIX + "(none)" + STORY_PREFIX, b_text)[carried].sum()
    out = []
    for a, b in eps:
        bits = reader.word_bits(NOTE_PREFIX + " ".join(a_words[a:b]) + STORY_PREFIX, b_text)
        out.append((base - bits[carried].sum()) / (b - a))
    return np.array(out)


def kept_token_bits(
    reader: Reader, a_text: str, keep: Sequence[tuple[int, int]], b_text: str
) -> NDArray[np.float64]:
    """Bits for each word of `b_text` when memory is the model's own cached state for the kept
    word spans of A, computed while reading all of A (as EM-LLM keeps its episodes), instead of
    the kept words read again in a fresh context. The note header stays; positions are not
    renumbered, so each kept token keeps the place it had in A."""
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import DynamicCache  # pyright: ignore

    tok, model = reader.tok, reader.model
    head = NOTE_PREFIX
    enc = tok(head + a_text, return_offsets_mapping=True, add_special_tokens=False)
    ids = list(enc["input_ids"])
    a_spans = [(m.start() + len(head), m.end() + len(head)) for m in _WORD.finditer(a_text)]
    keep_chars = [(a_spans[a][0], a_spans[b - 1][1]) for a, b in keep]
    idx = []
    for t, (s, e) in enumerate(enc["offset_mapping"]):
        if s < len(head) or any(s < ke and e > ks for ks, ke in keep_chars):
            idx.append(t)
    dev = model.device
    with torch.inference_mode():
        cache = model(torch.tensor([ids], device=dev), use_cache=True).past_key_values
        sel = torch.tensor(idx, device=dev)
        legacy = tuple(
            (cache.key_cache[i][:, :, sel], cache.value_cache[i][:, :, sel])
            for i in range(len(cache.key_cache))
        )
        kept = DynamicCache.from_legacy_cache(legacy)
        b_enc = tok(STORY_PREFIX + b_text, return_offsets_mapping=True, add_special_tokens=False)
        b_ids = list(b_enc["input_ids"])
        pos = torch.arange(len(ids), len(ids) + len(b_ids), device=dev)[None]
        mask = torch.ones((1, len(idx) + len(b_ids)), dtype=torch.long, device=dev)
        x = torch.tensor([b_ids], device=dev)
        logits = (
            model(
                x,
                past_key_values=kept,
                position_ids=pos,
                attention_mask=mask,
                cache_position=torch.arange(len(idx), len(idx) + len(b_ids), device=dev),
            )
            .logits[0]
            .float()
        )
        # the first B token is predicted by the last kept token's logits, which we did not keep;
        # it belongs to the header ("The story continues:"), so it is not scored anyway
        lp = torch.log_softmax(logits[:-1], -1).gather(1, x[0, 1:, None])[:, 0].cpu().numpy()
    bits = -lp / np.log(2)  # bits[j] is token j + 1 of STORY_PREFIX + b_text
    spans = [
        (m.start() + len(STORY_PREFIX), m.end() + len(STORY_PREFIX)) for m in _WORD.finditer(b_text)
    ]
    starts = np.array([s for s, _ in spans])
    out = np.zeros(len(spans))
    for t in range(1, len(b_ids)):
        a, b = b_enc["offset_mapping"][t]
        if b <= a or a < len(STORY_PREFIX) - 1:
            continue
        k = int(np.searchsorted(starts, a, side="right")) - 1
        if k < 0 or a >= spans[k][1]:
            k += 1
        if 0 <= k < len(spans):
            out[k] += bits[t - 1]
    return out
