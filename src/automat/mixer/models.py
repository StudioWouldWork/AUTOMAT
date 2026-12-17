"""Predictors: model APIs behind one call, plus a simulated pool for offline runs and tests.

Any OpenAI-compatible endpoint works: OpenRouter (free and paid models), a local llama.cpp
`llama-server`, vLLM or Ollama serving MiniCPM-o 4.5. The standard library does the HTTP, so this
adds no dependencies. Keys are read from environment variables and never written to run folders.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from automat.mixer.tasks import Task, View


@dataclass(frozen=True)
class Reply:
    text: str
    cost_usd: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    graded: tuple[str, bool] | None = None  # set by simulated predictors, which skip grading
    error: str | None = None
    shadow_usd: float = 0.0  # what a free call is priced at for the budget rule; never billed


class Predictor(Protocol):
    name: str  # unique, includes the view, e.g. "gemma-4-31b@image"
    view: View

    def ask(self, task: Task) -> Reply: ...


def _stable(*parts: object) -> random.Random:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


@dataclass
class Simulated:
    """A model with a known skill per task kind and view, for checking the mixer offline.

    `skill` maps "code", "vision" (text view) and "vision@image" to P(correct). `drift` changes
    skill from a task index on, to check that re-probing notices a model getting better.
    Wrong answers come from a small shared pool, so wrong models sometimes agree, as real ones do.
    """

    name: str
    view: View
    skill: dict[str, float]
    usd_per_call: dict[str, float] = field(default_factory=dict)
    drift: dict[int, dict[str, float]] = field(default_factory=dict)
    seed: int = 0
    clock: int = 0  # the run sets this to the task's index, so drift follows tasks, not calls

    def _skill(self, key: str) -> float:
        s = self.skill.get(key, 0.0)
        for start in sorted(self.drift):
            if self.clock >= start and key in self.drift[start]:
                s = self.drift[start][key]
        return s

    def ask(self, task: Task) -> Reply:
        key = task.kind if (task.kind == "code" or self.view == "text") else "vision@image"
        p = self._skill(key)
        rng = _stable(self.seed, self.name, task.id)
        correct = rng.random() < p
        if correct:
            ans = "ok" if task.kind == "code" else str(task.answer)
        else:
            ans = f"wrong{_stable(self.seed, task.id, rng.random()).randrange(3)}"
        cost = self.usd_per_call.get(key, 0.0)
        return Reply(text=ans, cost_usd=cost, graded=(ans, correct))


@dataclass
class OpenAICompatible:
    """One model at an OpenAI-compatible /chat/completions endpoint.

    Cost per call is, in order of preference: the provider's own reported cost (OpenRouter returns
    `usage.cost` when asked), else tokens x the per-million prices given here, plus
    `usd_per_second` x wall time (for a local model, electricity). Free models still spend quota;
    `shadow_usd_per_call` prices that so the budget rule can weigh it; it is never counted as spend.
    """

    name: str
    model: str
    view: View = "text"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str | None = "OPENROUTER_API_KEY"
    usd_per_mtok_in: float = 0.0
    usd_per_mtok_out: float = 0.0
    usd_per_second: float = 0.0
    shadow_usd_per_call: float = 0.0
    min_interval_s: float = 3.2  # OpenRouter free models allow 20 requests a minute
    max_tokens: int = 1024
    timeout_s: float = 120.0
    extra: dict[str, Any] = field(default_factory=dict)
    _last: float = 0.0

    def _content(self, task: Task) -> Any:
        if self.view == "image":
            assert task.png is not None and task.image_prompt is not None
            url = "data:image/png;base64," + base64.b64encode(task.png).decode()
            return [
                {"type": "text", "text": task.image_prompt},
                {"type": "image_url", "image_url": {"url": url}},
            ]
        return task.prompt

    def ask(self, task: Task) -> Reply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": self._content(task)}],
            "max_tokens": self.max_tokens,
            "temperature": 0,
            **self.extra,
        }
        if "openrouter.ai" in self.base_url:
            body["usage"] = {"include": True}
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise RuntimeError(f"{self.name}: set {self.api_key_env}")
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        for attempt in range(4):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            t0 = time.monotonic()
            self._last = t0
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    data = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503) and attempt < 3:
                    time.sleep(10 * 2**attempt)
                    continue
                return Reply(text="", cost_usd=0.0, error=f"HTTP {e.code}: {e.read()[:300]!r}")
            except (urllib.error.URLError, TimeoutError) as e:
                return Reply(text="", cost_usd=0.0, error=str(e))
        else:  # pragma: no cover
            return Reply(text="", cost_usd=0.0, error="retries exhausted")
        latency = time.monotonic() - t0
        usage = data.get("usage") or {}
        pin, pout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        if usage.get("cost") is not None:
            cost = float(usage["cost"])
        else:
            cost = (pin * self.usd_per_mtok_in + pout * self.usd_per_mtok_out) / 1e6
        cost += self.usd_per_second * latency
        shadow = self.shadow_usd_per_call
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            return Reply(
                "",
                cost,
                pin,
                pout,
                latency,
                error=f"no content: {str(data)[:300]}",
                shadow_usd=shadow,
            )
        return Reply(text, cost, pin, pout, latency, shadow_usd=shadow)


@dataclass
class MiniCPMChat:
    """MiniCPM-o 4.5 on your own GPU, through its chat() API, with vision on.

    Loads the same pinned revision as `automat.surprise.minicpm` (8-bit), but with the vision
    tower, which the surprise bench leaves off. Cost is electricity: `usd_per_second` x wall time.
    The default assumes about 400 W at the wall and $0.15 per kWh; put in your own numbers.
    Needs `uv sync --extra gpu`. Not run in CI, which has no GPU.
    """

    name: str
    view: View = "text"
    model: str = "openbmb/MiniCPM-o-4_5"
    quantize: str = "8bit"
    usd_per_second: float = 400 / 1000 / 3600 * 0.15
    max_new_tokens: int = 1024
    _model: Any = None
    _tok: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # pyright: ignore[reportMissingImports]
        from transformers import (  # pyright: ignore[reportMissingImports]
            AutoModel,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        from automat.surprise.minicpm import (
            MINICPM_REVISION,
            UNQUANTIZED,
            skip_unused_remote_imports,
        )

        kw: dict[str, Any] = {}
        if self.quantize != "none":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=self.quantize == "8bit",
                load_in_4bit=self.quantize == "4bit",
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=UNQUANTIZED,
            )
            kw["device_map"] = {"": "cuda"}
        with skip_unused_remote_imports():
            m = AutoModel.from_pretrained(
                self.model,
                revision=MINICPM_REVISION,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                init_vision=True,
                init_audio=False,
                init_tts=False,
                **kw,
            )
            self._tok = AutoTokenizer.from_pretrained(
                self.model, revision=MINICPM_REVISION, trust_remote_code=True
            )
        self._model = (m if kw else m.to("cuda")).eval()

    def ask(self, task: Task) -> Reply:
        self._load()
        if self.view == "image":
            import io

            from PIL import Image  # pyright: ignore[reportMissingImports]

            assert task.png is not None
            img = Image.open(io.BytesIO(task.png)).convert("RGB")
            content: list[Any] = [img, task.image_prompt]
        else:
            content = [task.prompt]
        t0 = time.monotonic()
        try:
            text = self._model.chat(
                msgs=[{"role": "user", "content": content}],
                tokenizer=self._tok,
                max_new_tokens=self.max_new_tokens,
                sampling=False,
            )
        except Exception as e:  # remote code: report, don't crash the run
            return Reply(text="", cost_usd=0.0, error=f"{type(e).__name__}: {e}")
        dt = time.monotonic() - t0
        return Reply(text=str(text), cost_usd=self.usd_per_second * dt, latency_s=dt)


def build(spec: dict[str, Any], seed: int = 0) -> list[Predictor]:
    """Predictors from one config entry. A model with views [text, image] becomes two predictors."""
    spec = dict(spec)
    kind = spec.pop("backend", "openai")
    views: list[View] = spec.pop("views", ["text"])
    base = spec.pop("name")
    out: list[Predictor] = []
    for v in views:
        name = f"{base}@{v}"
        if kind == "simulated":
            out.append(Simulated(name=name, view=v, seed=seed, **spec))
        elif kind == "openai":
            out.append(OpenAICompatible(name=name, view=v, **spec))
        elif kind == "minicpm":
            out.append(MiniCPMChat(name=name, view=v, **spec))
        else:
            raise ValueError(f"unknown backend {kind!r}")
    return out
