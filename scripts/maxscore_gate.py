"""The gate arm of a max-score run: the full trust gate around one model on GSM8K-Platinum.

1. Dev: learn trust and keep-or-drop on GSM8K *train* (labels allowed there), then freeze.
2. Test: answer GSM8K-Platinum with the frozen gate. Every submitted answer comes from the official
   lm-eval prompt and is scored with lm-eval's own extractor and exact match
   (automat.maxscore.gate).

Writes <out>/gate/: config.json, gate_dev.json (the frozen state), picks.jsonl and summary.md.

    uv run --with datasets python scripts/maxscore_gate.py --out runs/maxscore/<run> --limit 200
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from automat.maxscore.gate import STOP, Gate, GateConfig, exact_match
from automat.mixer.mix import MixerConfig


def make_ask(base_url: str, model: str, max_tokens: int, timeout: float):
    def ask(prompt: str, temperature: float) -> str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop": STOP,
        }
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    out = json.loads(r.read())
                return out["choices"][0]["message"].get("content") or ""
            except OSError:
                time.sleep(2**attempt)
        return ""

    return ask


def load(name: str, split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset  # pyright: ignore[reportMissingImports]

    return [dict(r) for r in load_dataset(name, "main", split=split)]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> None:
    ap = argparse.ArgumentParser(description="The gate arm of a max-score run.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="gpt-oss:20b")
    ap.add_argument("--limit", type=int, default=200, help="test questions; 0 = all 1,209")
    ap.add_argument("--dev", type=int, default=100, help="GSM8K train questions to learn trust on")
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--usd-per-call", type=float, default=0.0001, help="electricity per call")
    ap.add_argument("--self-memory", action="store_true", help="separate arm; runs one at a time")
    ap.add_argument("--order-seed", type=int, default=0, help="question order, for self-memory")
    a = ap.parse_args()

    out = a.out / ("gate-self-memory" if a.self_memory else "gate")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    ask = make_ask(a.base_url, a.model, a.max_tokens, timeout=600)
    cfg = GateConfig(
        k_max=a.k_max,
        usd_per_call=a.usd_per_call,
        mixer=MixerConfig(bits_per_usd=2000.0, min_calls=10),
    )
    gate = Gate(cfg)

    # 1. dev: labels allowed. Every dev question gets the full budget, so trust is learned fairly.
    dev = load("openai/gsm8k", "train")
    random.Random(0).shuffle(dev)
    dev = dev[: a.dev]
    t0 = time.time()

    def dev_one(r: dict[str, Any]) -> tuple[list[str], str | None, str]:
        g = Gate(GateConfig(k_min=a.k_max, k_max=a.k_max))  # sample fully; no early stop on dev
        d = g.answer(r["question"], ask)
        return d.samples, d.check, r["answer"]

    with ThreadPoolExecutor(a.workers) as ex:
        for samples, check, truth in ex.map(dev_one, dev):
            # learn in the test-time regime: a few samples plus the check, as early stopping sees
            # them, so keep-or-drop prices the check where it matters most
            b = cfg.k_min
            for j in range(0, len(samples), b):
                gate.learn(samples[j : j + b], check, truth)
    gate.freeze()
    gate.save(out / "gate_dev.json")
    t_dev = time.time() - t0

    # 2. test: frozen gate, official prompt, lm-eval's scorer.
    test = load("madrylab/gsm8k-platinum", "test")
    ids = list(range(len(test)))[: a.limit or None]
    if a.self_memory:
        random.Random(a.order_seed).shuffle(ids)
    workers = 1 if a.self_memory else a.workers
    t1 = time.time()

    def test_one(i: int) -> dict[str, Any]:
        d = gate.answer(test[i]["question"], ask)
        return {"doc_id": i, **asdict(d), "target": test[i]["answer"]}

    with ThreadPoolExecutor(workers) as ex:
        picks = list(ex.map(test_one, ids))
    t_test = time.time() - t1

    with open(out / "picks.jsonl", "w") as f:
        for p in sorted(picks, key=lambda p: p["doc_id"]):
            p["exact_match"] = float(exact_match(p["answer"], p["target"]))
            f.write(json.dumps(p) + "\n")
    n = len(picks)
    k = sum(int(exact_match(p["answer"], p["target"])) for p in picks)
    lo, hi = wilson(k, n)
    calls = sum(p["calls"] for p in picks) / max(n, 1)
    lines = [
        f"# Gate arm{f' (self-memory, order seed {a.order_seed})' if a.self_memory else ''}",
        "",
        f"- Score: {k}/{n} = {k / max(n, 1):.1%} (95% interval {lo:.1%} to {hi:.1%})",
        f"- Gap to the 100% ceiling: {1 - k / max(n, 1):+.1%}",
        f"- Model calls per question: {calls:.2f} (the majority-vote arm uses 8)",
        f"- Program check kept after dev: {gate.check_kept}",
        f"- Dev: {len(dev)} GSM8K train questions, {t_dev / 60:.1f} min",
        f"- Test: {t_test / 60:.1f} min",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
