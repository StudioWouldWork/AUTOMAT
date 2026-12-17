"""End to end on a synthetic clip: config -> run folder -> traces -> timeline HTML."""

import numpy as np
import polars as pl
import soundfile as sf
import yaml

from automat.bench import BenchConfig, peak_hit_rate, pick_peaks, run_bench
from automat.cli import main
from automat.surprise import Trace


def make_clip(path, sr=16_000):
    """Quiet tone, then a loud noise burst at 4 s, then a different tone: one clear boundary."""
    t = np.arange(int(8 * sr)) / sr
    x = 0.05 * np.sin(2 * np.pi * 220 * t)
    burst = (t >= 4) & (t < 4.5)
    x[burst] += np.random.default_rng(0).normal(0, 0.5, burst.sum())
    x[t >= 4.5] = 0.05 * np.sin(2 * np.pi * 880 * t[t >= 4.5])
    sf.write(path, x, sr)


def write_config(tmp_path):
    make_clip(tmp_path / "clip.wav")
    pl.DataFrame(
        {"t": np.arange(0, 8, 0.5), "value": np.r_[np.zeros(8), [1.0], np.zeros(7)]}
    ).write_parquet(tmp_path / "replay.parquet")
    cfg = {
        "name": "smoke",
        "clips": [{"id": "clip", "audio": "clip.wav", "replay": "replay.parquet"}],
        "models": [
            {"backend": "loudness"},
            {"backend": "foote", "options": {"kernel_seconds": 2.0}},
        ],
        "runs_dir": str(tmp_path / "runs"),
        "cache_dir": str(tmp_path / "cache"),
    }
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_bench_end_to_end(tmp_path):
    cfg_path = write_config(tmp_path)
    run = run_bench(BenchConfig.load(cfg_path))
    traces = {t.model: t for t in run.traces("clip")}
    assert set(traces) == {"loudness", "foote"}
    assert run.manifest()["from_cache"] == []

    loud = traces["loudness"]
    assert abs(loud.t[np.argmax(loud.value)] - 4.25) < 0.3
    peaks = pick_peaks(traces["foote"].t, traces["foote"].value, top=1)
    assert peak_hit_rate(peaks, [4.25], tolerance=1.0) == 1.0

    again = run_bench(BenchConfig.load(cfg_path))
    assert sorted(again.manifest()["from_cache"]) == ["clip/foote", "clip/loudness"]

    assert main(["viz", "timeline", str(run.path)]) == 0
    html = run.path / "figures" / "clip.timeline.html"
    assert html.exists() and html.stat().st_size > 100_000


def test_trace_round_trip(tmp_path):
    tr = Trace(
        "c", "m", "1", "text", "bits", np.array([0.0, 1.0]), np.array([2.0, 3.0]), ["a", "b"]
    )
    tr.write(tmp_path / "t.parquet")
    back = Trace.read(tmp_path / "t.parquet")
    assert back.label == ["a", "b"] and back.unit == "bits" and np.allclose(back.value, tr.value)


def test_peak_hit_rate_edges():
    assert peak_hit_rate([], [1.0], 0.5) == 0.0
    assert np.isnan(peak_hit_rate([1.0], [], 0.5))
    assert peak_hit_rate([1.0, 10.0], [1.4, 5.0], 0.5) == 0.5


def test_bench_reads_transcripts(tmp_path):
    from automat.data import Line, Session, write_sessions

    write_sessions(
        [
            Session(
                id="ep-1",
                show="x",
                genre="podcast",
                source="t",
                lines=[Line(t_start=0, speaker="A", text="hi")],
            )
        ],
        tmp_path / "corpus.jsonl",
    )
    cfg = BenchConfig.model_validate(
        {
            "name": "t",
            "clips": [{"id": "ep-1", "transcript": str(tmp_path / "corpus.jsonl")}],
            "models": [],
            "runs_dir": str(tmp_path / "runs"),
        }
    )
    run = run_bench(cfg)
    assert run.manifest()["clips"]["ep-1"]["session"] == "ep-1"
