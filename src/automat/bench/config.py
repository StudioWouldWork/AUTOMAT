"""Run configs: plain YAML, read into typed models, saved into every run folder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ClipSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    audio: Path | None = None
    replay: Path | None = None
    video: Path | None = None
    transcript: Path | None = None  # corpus file in the common format (automat.data)
    session: str | None = None  # which session in it; defaults to the clip's id


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    options: dict[str, Any] = Field(default_factory=dict)


class BenchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    clips: list[ClipSpec]
    models: list[ModelSpec]
    runs_dir: Path = Path("runs")
    cache_dir: Path = Path("cache/traces")

    @classmethod
    def load(cls, path: str | Path) -> BenchConfig:
        path = Path(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg = cls.model_validate(raw)
        # Paths in a config are relative to the config file.
        base = path.parent
        for c in cfg.clips:
            if c.audio is not None and not c.audio.is_absolute():
                c.audio = base / c.audio
            if c.replay is not None and not c.replay.is_absolute():
                c.replay = base / c.replay
            if c.video is not None and not c.video.is_absolute():
                c.video = base / c.video
            if c.transcript is not None and not c.transcript.is_absolute():
                c.transcript = base / c.transcript
        for m in cfg.models:  # audio a model hears before each clip
            pre = m.options.get("preroll")
            if isinstance(pre, str) and pre and not Path(pre).is_absolute():
                m.options["preroll"] = str(base / pre)
        if "runs_dir" in raw and not cfg.runs_dir.is_absolute():
            cfg.runs_dir = base / cfg.runs_dir
        if "cache_dir" in raw and not cfg.cache_dir.is_absolute():
            cfg.cache_dir = base / cfg.cache_dir
        return cfg
