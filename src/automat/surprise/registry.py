"""Backends by name. GPU backends are imported lazily, so the laptop never needs torch."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from automat.surprise.base import SurpriseModel

_BACKENDS: dict[str, str] = {
    "loudness": "automat.surprise.baselines:Loudness",
    "foote": "automat.surprise.baselines:FooteNovelty",
    "pause": "automat.surprise.baselines:Pause",
    # These two import torch only when a trace is made (the `gpu` extra).
    "causal-lm": "automat.surprise.text_lm:CausalLM",
    "minicpm-o": "automat.surprise.minicpm:MiniCPMo",
}


def available() -> list[str]:
    return sorted(_BACKENDS)


def create(backend: str, /, **options: Any) -> SurpriseModel:
    try:
        target = _BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown surprise backend {backend!r}; have {available()}") from None
    module, attr = target.split(":")
    factory: Callable[..., SurpriseModel] = getattr(importlib.import_module(module), attr)
    return factory(**options)
