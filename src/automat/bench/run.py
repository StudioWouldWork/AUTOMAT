"""Run folders and the bench loop.

A run folder holds everything needed to compare and re-plot a run on another machine:

    runs/<UTC time>-<name>/
      config.yaml     the config as run
      manifest.json   git commit, machine, versions, which traces came from cache
      traces/<clip>/<model>.parquet
"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import yaml

from automat import __version__
from automat.bench.config import BenchConfig, ClipSpec
from automat.data import Session, read_sessions
from automat.surprise import Clip, Trace, create


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class RunFolder:
    path: Path

    @classmethod
    def create(cls, runs_dir: Path, name: str) -> RunFolder:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        runs_dir.mkdir(parents=True, exist_ok=True)
        for n in range(1, 1000):
            path = runs_dir / (f"{stamp}-{name}" if n == 1 else f"{stamp}-{name}-{n}")
            try:
                path.mkdir()
                return cls(path)
            except FileExistsError:
                continue
        raise RuntimeError(f"could not create a run folder in {runs_dir}")

    def trace_path(self, clip: str, model: str) -> Path:
        return self.path / "traces" / clip / f"{model}.parquet"

    def traces(self, clip: str) -> list[Trace]:
        folder = self.path / "traces" / clip
        return [Trace.read(p) for p in sorted(folder.glob("*.parquet"))]

    def clips(self) -> list[str]:
        folder = self.path / "traces"
        return sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.exists() else []

    def manifest(self) -> dict:
        return json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))


def load_session(spec: ClipSpec, corpora: dict[Path, list[Session]]) -> Session | None:
    if spec.transcript is None:
        return None
    if spec.transcript not in corpora:
        corpora[spec.transcript] = read_sessions(spec.transcript)
    want = spec.session or spec.id
    for s in corpora[spec.transcript]:
        if s.id == want:
            return s
    raise ValueError(f"session {want!r} not found in {spec.transcript}")


def run_bench(cfg: BenchConfig) -> RunFolder:
    run = RunFolder.create(cfg.runs_dir, cfg.name)
    (run.path / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    cached: list[str] = []
    clip_meta: dict[str, dict] = {}
    corpora: dict[Path, list[Session]] = {}
    clips: list[tuple[Clip, str]] = []
    for spec in cfg.clips:
        session = load_session(spec, corpora)
        clip = Clip(
            id=spec.id, audio=spec.audio, replay=spec.replay, session=session, video=spec.video
        )
        key = clip.content_hash()
        clips.append((clip, key))
        clip_meta[spec.id] = {
            "hash": key,
            "audio": str(spec.audio) if spec.audio else None,
            "replay": str(spec.replay) if spec.replay else None,
            "transcript": str(spec.transcript) if spec.transcript else None,
            "session": session.id if session else None,
        }
    # One model at a time, released before the next, so models that each fit the GPU alone can
    # share a config.
    for m in cfg.models:
        model = create(m.backend, **m.options)
        for clip, key in clips:
            cache = cfg.cache_dir / model.name / model.version / f"{key}.parquet"
            if cache.exists():
                trace = replace(Trace.read(cache), clip=clip.id)
                cached.append(f"{clip.id}/{model.name}")
            else:
                trace = model.trace(clip)
                trace.write(cache)
            trace.write(run.trace_path(clip.id, model.name))
        close = getattr(model, "close", None)
        if callable(close):
            close()
        del model
    manifest = {
        "automat": __version__,
        "commit": _git_commit(),
        "machine": platform.node(),
        "python": platform.python_version(),
        "created": datetime.now(UTC).isoformat(),
        "clips": clip_meta,
        "from_cache": cached,
    }
    (run.path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return run
