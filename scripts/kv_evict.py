"""Keep-or-drop as KV cache eviction: surprise and use against recency and H2O at equal budgets.

    python scripts/kv_evict.py MODEL_DIR DATA_DIR OUT_DIR [--quick]

MODEL_DIR: a Qwen3 checkpoint in Hugging Face layout (config.json, model.safetensors, tokenizer).
DATA_DIR: nltk_data `gutenberg/` and the NFRD github checkout `nfrd/` (story_transcript/,
segmentation/rep_results.csv, segmentation/alldata_run2.mat). See docs/kv_eviction.md.

Writes OUT_DIR/results.json (every run) and OUT_DIR/tokens_<doc>_<policy>_<budget>.npz (per token
bits, lifetimes, kept-at-end) for the boundary analysis.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from automat.bench.kv_evict import POLICIES, LayerBook, choose_keep, plan, slot_scores

LN2 = float(np.log(2))


class Streamer:
    def __init__(self, model_dir: str, threads: int) -> None:
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float32, attn_implementation="eager"
        ).eval()
        self.n_layers = self.model.config.num_hidden_layers

    @torch.inference_mode()
    def run(
        self,
        ids: np.ndarray,
        policy: str,
        budget: int | None,
        *,
        chunk: int = 32,
        cuts: list[int] | None = None,
        sinks: int = 4,
        recent_frac: float = 0.5,
        decay: float = 0.9,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Read `ids` chunk by chunk, evicting to `budget` slots per layer after each chunk.

        budget None keeps everything. `cuts` forces chunk edges (e.g. a question gets its own
        chunk). Returns per position: bits (-log2 p of the token, nan for the first), argmax
        correctness, lifetime (tokens read while it stayed, averaged over layers; censored at
        the end) and kept_end (share of layers still holding it at the end).
        """
        n = len(ids)
        edges = sorted(set(list(range(0, n, chunk)) + (cuts or []) + [n]))
        rng = np.random.default_rng(seed)
        cache = DynamicCache()
        books = [LayerBook() for _ in range(self.n_layers)]
        bits = np.full(n, np.nan)
        correct = np.zeros(n, dtype=bool)
        surprise = np.zeros(n)  # bits as read, under the cache at the time (what a policy may use)
        evicted_at = np.full((self.n_layers, n), -1, dtype=np.int64)
        prev_logits: torch.Tensor | None = None
        need_attn = policy in ("h2o", "ledger")
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            x = torch.tensor(ids[a:b])[None]
            length = cache.get_seq_length()
            out = self.model(
                input_ids=x,
                position_ids=torch.arange(a, b)[None],
                cache_position=torch.arange(length, length + (b - a)),
                past_key_values=cache,
                use_cache=True,
                output_attentions=need_attn,
            )
            logits = out.logits[0].float()
            if prev_logits is not None:
                logits = torch.cat([prev_logits[None], logits], 0)
                tgt = torch.tensor(ids[a:b])
                lp = torch.log_softmax(logits[:-1], -1)
                first = a
            else:
                tgt = torch.tensor(ids[a + 1 : b])
                lp = torch.log_softmax(logits[:-1], -1)
                first = a + 1
            got = lp.gather(1, tgt[:, None])[:, 0].numpy()
            bits[first:b] = -got / LN2
            correct[first:b] = (lp.argmax(-1) == tgt).numpy()
            surprise[first:b] = bits[first:b]
            if first == 1:
                surprise[0] = float(np.nanmax(bits[1:b])) if b > 1 else 0.0
            prev_logits = out.logits[0, -1].float()
            new_pos = np.arange(a, b)
            for layer, book in enumerate(books):
                book.append(new_pos)
                if need_attn:
                    att = out.attentions[layer][0]  # heads, queries, keys
                    book.add_attention(att.sum(dim=(0, 1)).double().numpy(), decay)
            if budget is None:
                continue
            s_n, r_n = plan(policy, budget, sinks, recent_frac)
            shared: np.ndarray | None = None
            for layer, book in enumerate(books):
                if len(book.pos) <= budget:
                    continue
                if policy in ("recent", "surprise") and shared is not None:
                    idx = shared  # same choice in every layer: no need to score again
                else:
                    score = slot_scores(policy, book, surprise, rng)
                    idx = choose_keep(score, budget, sinks=s_n, recent=r_n)
                    if policy in ("recent", "surprise"):
                        shared = idx
                gone = np.setdiff1d(np.arange(len(book.pos)), idx)
                evicted_at[layer, book.pos[gone]] = b
                book.keep(idx)
                t = torch.from_numpy(idx)
                cache.key_cache[layer] = cache.key_cache[layer][:, :, t]
                cache.value_cache[layer] = cache.value_cache[layer][:, :, t]
        life = np.where(evicted_at < 0, n, evicted_at) - np.arange(n)[None]
        kept_end = (evicted_at < 0).mean(axis=0)
        return {
            "bits": bits,
            "correct": correct,
            "lifetime": life.mean(axis=0),
            "kept_end": kept_end,
        }


def gutenberg_doc(path: Path, tok, n_tokens: int) -> np.ndarray:
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"\s*\n\s*\n\s*", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    start = len(text) // 5  # skip front matter and the opening chapter
    start = text.index("\n\n", start) + 2
    ids = tok(text[start : start + 12 * n_tokens], add_special_tokens=False)["input_ids"]
    return np.array(ids[:n_tokens], dtype=np.int64)


def story_doc(path: Path, tok) -> np.ndarray:
    text = " ".join(path.read_text(encoding="utf-8", errors="ignore").split())
    return np.array(tok(text, add_special_tokens=False)["input_ids"], dtype=np.int64)


PASSKEY_FACT = " (Remember this: the code for the blue locker is {code}.)"
PASSKEY_Q = (
    "\n\nQuestion: what is the code for the blue locker?\nAnswer: the code for the blue locker is"
)


def passkey_doc(tok, story: np.ndarray, depth: float, code: str) -> tuple[np.ndarray, int, int]:
    """The story with a fact at `depth`, then the question: (ids, question start, answer start)."""
    text = tok.decode(story)
    sents = [m.end() for m in re.finditer(r"[.!?]\s", text)]
    at = min(sents, key=lambda s: abs(s - depth * len(text)))
    doc = text[:at].rstrip() + PASSKEY_FACT.format(code=code) + " " + text[at:]
    ids = tok(doc + PASSKEY_Q, add_special_tokens=False)["input_ids"]
    q = len(tok(doc, add_special_tokens=False)["input_ids"])
    ans = tok(" " + code + ".", add_special_tokens=False)["input_ids"]
    return np.array(ids + ans, dtype=np.int64), q, len(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--tokens", type=int, default=3072)
    ap.add_argument("--budgets", default="128,256,512")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-passkey", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    st = Streamer(args.model_dir, args.threads)
    tok = st.tok
    budgets = [int(b) for b in args.budgets.split(",")]

    gut = args.data_dir / "gutenberg"
    nfrd = args.data_dir / "nfrd" / "story_transcript"
    docs: dict[str, np.ndarray] = {}
    for name in ["austen-emma", "melville-moby_dick", "chesterton-thursday", "carroll-alice"]:
        docs[name] = gutenberg_doc(gut / f"{name}.txt", tok, args.tokens)
    for name in ["pieman", "eyespy", "oregon", "baseball"]:
        docs[name] = story_doc(nfrd / f"{name}_transcript.txt", tok)[: args.tokens]
    if args.quick:
        docs = {"pieman": docs["pieman"]}
        budgets = budgets[:1]

    results_path = args.out_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(r["kind"], r["doc"], r["policy"], r["budget"], r.get("trial")) for r in results}

    def save() -> None:
        results_path.write_text(json.dumps(results, indent=1))

    if not args.skip_ppl:
        for name, ids in docs.items():
            for policy, budget in [("full", None)] + [(p, b) for b in budgets for p in POLICIES]:
                key = ("ppl", name, policy, budget, None)
                if key in done:
                    continue
                t0 = time.time()
                r = st.run(ids, policy if budget else "recent", budget, chunk=args.chunk)
                np.savez_compressed(
                    args.out_dir / f"tokens_{name}_{policy}_{budget}.npz", ids=ids, **r
                )
                results.append(
                    {
                        "kind": "ppl",
                        "doc": name,
                        "policy": policy,
                        "budget": budget,
                        "n": len(ids),
                        "bits": float(np.nanmean(r["bits"])),
                        "seconds": round(time.time() - t0, 1),
                    }
                )
                save()
                print(results[-1], flush=True)

    if not args.skip_passkey:
        rng = np.random.default_rng(1)
        trials = []
        for name in ["eyespy", "oregon", "baseball", "austen-emma"]:
            for depth in (0.1, 0.4, 0.7):
                code = " ".join(str(d) for d in rng.integers(0, 10, 4))
                trials.append((name, depth, code))
        if args.quick:
            trials = trials[:2]
        for i, (name, depth, code) in enumerate(trials):
            ids, q, ans = passkey_doc(
                tok,
                docs[name][:2048],
                depth,
                code,
            )
            for policy, budget in [("full", None)] + [(p, b) for b in budgets for p in POLICIES]:
                key = ("passkey", name, policy, budget, i)
                if key in done:
                    continue
                r = st.run(ids, policy if budget else "recent", budget, chunk=args.chunk, cuts=[q])
                digits = [t for t in range(ans, len(ids)) if tok.decode(ids[t]).strip().isdigit()]
                results.append(
                    {
                        "kind": "passkey",
                        "doc": name,
                        "policy": policy,
                        "budget": budget,
                        "trial": i,
                        "depth": depth,
                        "n": len(ids),
                        "answer_bits": float(np.sum(r["bits"][digits])),
                        "all_digits_right": bool(r["correct"][digits].all()),
                        "digits_right": float(r["correct"][digits].mean()),
                    }
                )
                save()
                print(results[-1], flush=True)


if __name__ == "__main__":
    main()
