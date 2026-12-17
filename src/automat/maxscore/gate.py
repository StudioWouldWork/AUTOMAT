"""The full trust gate around one model, on GSM8K-Platinum, under the fixed-harness rules.

What stays fixed (docs/max-scores.md): the official lm-eval prompt, its answer extractor and its
exact-match scorer, all copied here and checked against lm-eval 0.4.13. Every submitted answer is
one the official prompt produced.

What the gate adds:

- **Checks.** A second call asks the model for a Python `solve()` and runs it. The program's answer
  is never submitted. It is evidence for or against the official-prompt answers.
- **Trust learned on dev, frozen on test.** The mixer (`automat.mixer.mix`) learns how far to trust
  an official-prompt sample and a program check from GSM8K *train*, where the labels are allowed.
  Keep-or-drop decides whether the program check pays its cost. Then the state is frozen.
- **Keep what pays, per question.** Samples are drawn two at a time and sampling stops once the
  gate is sure (P of the top answer at or above `settle`), so easy questions cost 2 calls, not 8.
- **Self-memory (separate arm).** Optional: after a question the gate is very sure about, it
  updates its trust using its *own* answer as a pseudo-label. No labels, no grader output and no
  hidden tests ever enter memory, so it can't leak answers. It is reported apart from the main arm
  and run in several question orders, because it can make order matter.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from automat.mixer.mix import Mixer, MixerConfig, Vote, mix
from automat.mixer.tasks import extract_code, run_code

# -- the fixed harness: lm-eval's gsm8k_platinum_cot_zeroshot, v3.0 --------------------------------

STOP = ["Q:", "</s>", "<|im_end|>"]
FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]


def official_prompt(question: str) -> str:
    return f"Q: {question}\nA: Let's think step by step."


def extract(text: str) -> str:
    """lm-eval's flexible-extract filter: the last number-like match, else '[invalid]'."""
    found = FLEX.findall(text if isinstance(text, str) else "")
    if not found:
        return "[invalid]"
    m = [g for g in found[-1] if g]
    return m[0].strip() if m else "[invalid]"


def normalize(s: str) -> str:
    """lm-eval's exact_match preprocessing for this task: regexes_to_ignore, then lower case."""
    for r in IGNORE:
        s = re.sub(r, "", s)
    return s.lower()


def exact_match(pred: str, target: str) -> bool:
    return normalize(pred) == normalize(target)


# -- the check: a program the model writes, run in a separate process ---------------------------

CHECK_PROMPT = (
    "Write a Python function solve() that returns the final numeric answer to this problem. "
    "Reply with only the code in one ```python block.\n\nProblem: {question}"
)


def program_answer(reply: str) -> str | None:
    out = run_code(extract_code(reply), "solve", [[]])[0]
    if out in ("error",) or out.startswith("raise "):
        return None
    try:
        v = float(out)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.6g}"


# -- the gate ------------------------------------------------------------------------------------

Ask = Callable[[str, float], str]  # (prompt, temperature) -> reply text
SPACE = 10_000  # answer space for a numeric answer, as in the mixer's modelling choice
KIND = "gsm"


@dataclass
class GateConfig:
    k_min: int = 2
    k_max: int = 8
    batch: int = 2
    settle: float = 0.97  # stop sampling once P(top answer) reaches this
    temperature: float = 1.0
    self_memory: bool = False
    self_memory_at: float = 0.99  # only questions the gate is this sure about update memory
    usd_per_call: float = 0.0  # electricity per call, for keep-or-drop's price
    mixer: MixerConfig = field(default_factory=lambda: MixerConfig(bits_per_usd=2000.0))


@dataclass
class Decision:
    answer: str
    p_top: float
    samples: list[str]
    check: str | None
    calls: int


class Gate:
    def __init__(self, cfg: GateConfig | None = None) -> None:
        self.cfg = cfg or GateConfig()
        self.mixer = Mixer(["cot", "check"], self.cfg.mixer)
        self.frozen = False

    @property
    def check_kept(self) -> bool:
        return self.mixer.stats["check"].kept

    def _votes(self, samples: list[str], check: str | None, truth: str | None) -> list[Vote]:
        def ok(k: str) -> bool:
            return truth is not None and exact_match(k, truth)

        # The official-prompt sampler is the only source of answers, so it is never up for
        # dropping and carries no price here. Keep-or-drop prices the check, the optional extra.
        vs = [Vote("cot", normalize(s), ok(s), 0.0, KIND) for s in samples if s != "[invalid]"]
        if check is not None:
            vs.append(Vote("check", normalize(check), ok(check), self.cfg.usd_per_call, KIND))
        return vs

    def posterior(self, samples: list[str], check: str | None) -> dict[str, float]:
        """P over the official-prompt answers only: a check can support an answer, never add one."""
        votes = self._votes(samples, check, None)
        probs, _ = mix(self.mixer.experts(votes), SPACE)
        allowed = {normalize(s) for s in samples if s != "[invalid]"}
        return {k: p for k, p in probs.items() if k in allowed}

    def learn(self, samples: list[str], check: str | None, truth: str) -> None:
        """Dev only: labels allowed. Updates trust and keep-or-drop."""
        assert not self.frozen, "the gate is frozen: test labels never reach it"
        votes = self._votes(samples, check, truth)
        if votes:
            self.mixer.observe("dev", votes, SPACE, [])
            self.mixer.stats["cot"].kept = True

    def remember(self, samples: list[str], check: str | None, answer: str) -> None:
        """Self-memory: the gate's own sure answer as a pseudo-label. No outside labels."""
        votes = self._votes(samples, check, answer)
        if votes:
            self.mixer.observe("self", votes, SPACE, [])
            self.mixer.stats["cot"].kept = True

    def freeze(self) -> None:
        self.frozen = True

    def answer(self, question: str, ask: Ask) -> Decision:
        cfg = self.cfg
        raw: list[str] = []
        check: str | None = None
        calls = 0
        if self.check_kept:
            check = program_answer(ask(CHECK_PROMPT.format(question=question), 0.0))
            calls += 1
        post: dict[str, float] = {}
        while len(raw) < cfg.k_max:
            for _ in range(min(cfg.batch, cfg.k_max - len(raw))):
                raw.append(extract(ask(official_prompt(question), cfg.temperature)))
                calls += 1
            post = self.posterior(raw, check)
            if len(raw) >= cfg.k_min and post and max(post.values()) >= cfg.settle:
                break
        if post:
            top = max(post, key=lambda k: post[k])
            # submit the original string of the first sample with the top normalized answer
            answer = next(s for s in raw if normalize(s) == top)
            p_top = post[top]
        else:
            answer, p_top = (raw[0] if raw else "[invalid]"), 0.0
        if cfg.self_memory and p_top >= cfg.self_memory_at:
            self.remember(raw, check, answer)
        return Decision(answer, p_top, raw, check, calls)

    def state(self) -> dict[str, object]:
        return {
            "frozen": self.frozen,
            "check_kept": self.check_kept,
            "stats": {k: asdict(v) for k, v in self.mixer.stats.items()},
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.state(), indent=2))
