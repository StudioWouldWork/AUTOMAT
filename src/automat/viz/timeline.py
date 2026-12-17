"""The timeline viewer (step 1 deliverable).

One clip on one time axis: spectrogram, one row per trace, and the replay heatmap, with the robot's
boundaries and the human ones as tick marks. Zooming one row zooms them all. Output is a single
HTML file that opens in any browser with no server.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from automat.surprise.audio import load_mono, log_spectrogram
from automat.surprise.base import Trace

ROBOT_BOUNDARY = "#c2410c"
HUMAN_BOUNDARY = "#1d4ed8"


def timeline_figure(
    traces: Sequence[Trace],
    *,
    title: str,
    audio: Path | None = None,
    replay: Path | None = None,
    robot_boundaries: Sequence[float] = (),
    human_boundaries: Sequence[float] = (),
    max_spectrogram_frames: int = 4000,
) -> go.Figure:
    rows: list[str] = []
    if audio is not None:
        rows.append("spectrogram")
    rows += [f"{t.model} ({t.unit})" for t in traces]
    if replay is not None:
        rows.append("most replayed")
    if not rows:
        raise ValueError("nothing to plot")

    heights = [2.0 if r == "spectrogram" else 1.0 for r in rows]
    fig = make_subplots(
        rows=len(rows),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=heights,
        subplot_titles=rows,
    )
    row = 1
    if audio is not None:
        x, sr = load_mono(audio, 16_000)
        f, t, db = log_spectrogram(x, sr)
        step = max(1, len(t) // max_spectrogram_frames)  # keep the file small for long clips
        keep = f <= 8000
        fig.add_trace(
            go.Heatmap(
                x=t[::step],
                y=f[keep],
                z=db[keep][:, ::step],
                colorscale="Greys",
                reversescale=True,
                showscale=False,
                hovertemplate="%{x:.2f}s · %{y:.0f} Hz<extra></extra>",
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Hz", row=row, col=1)
        row += 1
    for tr in traces:
        fig.add_trace(
            go.Scatter(
                x=tr.t,
                y=tr.value,
                mode="lines",
                line={"width": 1.2},
                name=tr.model,
                hovertemplate=f"%{{x:.2f}}s · %{{y:.3f}} {tr.unit}<extra>{tr.model}</extra>",
            ),
            row=row,
            col=1,
        )
        row += 1
    if replay is not None:
        rp = pl.read_parquet(replay)
        fig.add_trace(
            go.Heatmap(
                x=rp["t"].to_numpy(),
                y=[0],
                z=[rp["value"].to_numpy()],
                colorscale="Oranges",
                showscale=False,
                hovertemplate="%{x:.1f}s · %{z:.2f}<extra>replay</extra>",
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(showticklabels=False, row=row, col=1)

    for times, color, label in (
        (robot_boundaries, ROBOT_BOUNDARY, "robot boundary"),
        (human_boundaries, HUMAN_BOUNDARY, "human boundary"),
    ):
        for b in np.asarray(times, dtype=float):
            fig.add_vline(x=b, line={"color": color, "width": 1, "dash": "dot"}, opacity=0.8)
        if len(times):
            fig.add_trace(
                go.Scatter(x=[None], y=[None], mode="lines", line={"color": color}, name=label)
            )

    fig.update_xaxes(title_text="seconds", row=len(rows), col=1)
    fig.update_layout(
        title=title,
        height=180 * len(rows) + 120,
        template="plotly_white",
        hovermode="x unified",
        margin={"l": 70, "r": 20, "t": 70, "b": 50},
        legend={"orientation": "h", "y": -0.08},
    )
    return fig


def write_timeline(fig: go.Figure, path: Path, *, offline: bool = True) -> Path:
    """Write one HTML file. `offline` embeds plotly.js (about 4 MB) so it opens with no network."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs=True if offline else "cdn", full_html=True)
    return path
