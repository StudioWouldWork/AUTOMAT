"""Clips in, traces out."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import polars as pl
from numpy.typing import NDArray

from automat.data.corpus import Session

Modality = Literal["audio", "text", "omni", "video", "signal"]
Unit = Literal["bits", "dB", "novelty", "seconds", "share"]


@dataclass(frozen=True)
class Clip:
    """One recording to score: audio on disk, and optionally its transcript in the common format."""

    id: str
    audio: Path | None = None
    session: Session | None = None
    replay: Path | None = None  # most-replayed curve, Parquet with columns t, value
    video: Path | None = None  # picture, for models that watch (minicpm-o video and omni modes)

    def content_hash(self) -> str:
        """Hash of the audio bytes (or the transcript), for caching traces by content."""
        h = hashlib.sha256()
        if self.audio is not None:
            with self.audio.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        if self.session is not None:
            h.update(self.session.model_dump_json().encode())
        if self.video is not None:  # name and size: hashing gigabytes of video is slow
            st = self.video.stat()
            h.update(f"{self.video.name}:{st.st_size}".encode())
        return h.hexdigest()[:16]


@dataclass(frozen=True)
class Trace:
    """A signal over time from one model on one clip.

    `t` is in seconds from the clip's start. `label` optionally names what each value belongs to
    (a token, a word, a frame). Surprisal backends use unit "bits"; baselines use their own units.
    """

    clip: str
    model: str
    version: str
    modality: Modality
    unit: Unit
    t: NDArray[np.floating]
    value: NDArray[np.floating]
    label: list[str] | None = field(default=None)

    def __post_init__(self) -> None:
        object.__setattr__(self, "t", np.asarray(self.t, dtype=np.float64))
        object.__setattr__(self, "value", np.asarray(self.value, dtype=np.float64))
        if self.t.shape != self.value.shape:
            raise ValueError("t and value must have the same shape")
        if self.label is not None and len(self.label) != len(self.t):
            raise ValueError("label must have one entry per value")

    def to_frame(self) -> pl.DataFrame:
        cols: dict[str, object] = {"t": self.t, "value": self.value}
        if self.label is not None:
            cols["label"] = self.label
        return pl.DataFrame(cols)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "clip": self.clip,
            "model": self.model,
            "version": self.version,
            "modality": self.modality,
            "unit": self.unit,
        }
        import pyarrow.parquet as pq

        table = self.to_frame().to_arrow()
        table = table.replace_schema_metadata({f"automat.{k}": v for k, v in meta.items()})
        pq.write_table(table, path)

    @classmethod
    def read(cls, path: Path) -> Trace:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        meta = {
            k.decode().removeprefix("automat."): v.decode()
            for k, v in (table.schema.metadata or {}).items()
            if k.startswith(b"automat.")
        }
        df = pl.from_arrow(table)
        assert isinstance(df, pl.DataFrame)
        return cls(
            clip=meta["clip"],
            model=meta["model"],
            version=meta["version"],
            modality=meta["modality"],  # type: ignore[arg-type]
            unit=meta["unit"],  # type: ignore[arg-type]
            t=df["t"].to_numpy().astype(np.float64),
            value=df["value"].to_numpy().astype(np.float64),
            label=df["label"].to_list() if "label" in df.columns else None,
        )


@runtime_checkable
class SurpriseModel(Protocol):
    """What every backend implements. Construction takes keyword options from the run config."""

    name: str
    version: str
    modality: Modality

    def trace(self, clip: Clip) -> Trace: ...
