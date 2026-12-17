"""Step 1 segmentation: do a surprise curve's peaks fall where people mark event boundaries?

Every curve is scored the same way, on a 1 s grid, inside the speech span only (Pieman has 15 s
of music before the story; a loudness curve would find that edge for free):

- `rho`: Spearman correlation between the curve and the share of annotators pressing in each
  second, both smoothed with a `smooth_s` boxcar.
- `hit`: take the curve's K highest peaks at least `min_gap` apart, K = the number of consensus
  boundaries; the share of consensus boundaries with a peak within `tolerance` seconds.

- `partial`: like `rho`, after taking out (by rank regression) what the control curves explain
  in both, by default the `pause` and `loudness` baselines. This asks whether a curve knows
  something about boundaries beyond "the speaker went quiet".

All three get a p-value from circular shifts of the curve (at least `MIN_SHIFT` seconds), which keep
its own rhythm and smoothness but break its timing against the story. The settings below were fixed
before any curve was scored and are not tuned; `partial` was added after the first scores, to
answer whether the audio curves only find pauses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d
from scipy.stats import rankdata, spearmanr

from automat.bench.peaks import peak_hit_rate, pick_peaks
from automat.surprise.base import Trace

TOLERANCE = 3.0
MIN_GAP = 5.0
SMOOTH = 3.0
MIN_SHIFT = 10.0
N_SHIFTS = 2000


def on_grid(trace: Trace, start: float, end: float, bin_s: float = 1.0) -> NDArray[np.float64]:
    """The curve's maximum in each bin of [start, end); empty bins get the curve's minimum."""
    n = int(np.floor((end - start) / bin_s))
    out = np.full(n, np.nan)
    keep = (trace.t >= start) & (trace.t < start + n * bin_s) & np.isfinite(trace.value)
    idx = ((trace.t[keep] - start) // bin_s).astype(int)
    np.fmax.at(out, idx, trace.value[keep])
    floor = float(np.nanmin(trace.value[np.isfinite(trace.value)]))
    return np.where(np.isnan(out), floor, out)


@dataclass(frozen=True)
class SegmentationScore:
    model: str
    rho: float
    rho_p: float
    hit: float
    hit_p: float
    n_boundaries: int
    partial: float = float("nan")
    partial_p: float = float("nan")
    controls: tuple[str, ...] = ()


def _rho(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(spearmanr(x, y).statistic)  # pyright: ignore[reportAttributeAccessIssue]


def _residual(y: NDArray[np.float64], controls: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Ranks of y minus their least-squares fit on the ranks of the controls."""
    r = rankdata(y)
    if not controls:
        return r - r.mean()
    x = np.column_stack([np.ones_like(r), *[rankdata(c) for c in controls]])
    return r - x @ np.linalg.lstsq(x, r, rcond=None)[0]


def _corr(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _hit(grid: NDArray[np.float64], start: float, bounds: NDArray[np.float64], k: int) -> float:
    t = start + np.arange(len(grid)) + 0.5
    return peak_hit_rate(pick_peaks(t, grid, top=k, min_gap=MIN_GAP), bounds, TOLERANCE)


def score_trace(
    trace: Trace,
    agreement: NDArray[np.float64],
    boundaries: NDArray[np.float64],
    *,
    start: float,
    end: float,
    controls: list[Trace] | None = None,
    seed: int = 0,
) -> SegmentationScore:
    """Score one curve. `agreement` is the share of annotators per 1 s bin from time 0.
    `controls` are the curves taken out for `partial` (a curve is never its own control)."""
    grid = on_grid(trace, start, end)
    agree = np.asarray(agreement, dtype=np.float64)[int(start) : int(start) + len(grid)]
    if len(agree) < len(grid):
        grid = grid[: len(agree)]
    w = max(1, int(round(SMOOTH)))
    g_s, a_s = uniform_filter1d(grid, w), uniform_filter1d(agree, w)
    ctl = [c for c in (controls or []) if c.model != trace.model]
    c_s = [uniform_filter1d(on_grid(c, start, end)[: len(grid)], w) for c in ctl]
    a_res = _residual(a_s, c_s)
    partial = _corr(_residual(g_s, c_s), a_res) if ctl else float("nan")
    bounds = np.asarray(boundaries, dtype=np.float64)
    bounds = bounds[(bounds >= start) & (bounds < end)]
    k = len(bounds)
    rho = _rho(g_s, a_s)
    hit = _hit(grid, start, bounds, k)
    rng = np.random.default_rng(seed)
    n = len(grid)
    lo = int(MIN_SHIFT)
    shifts = rng.integers(lo, n - lo, size=N_SHIFTS) if n > 2 * lo else np.zeros(0, dtype=int)
    null_rho = np.array([_rho(np.roll(g_s, s), a_s) for s in shifts])
    null_hit = np.array([_hit(np.roll(grid, s), start, bounds, k) for s in shifts])
    if ctl:
        null_partial = np.array([_corr(_residual(np.roll(g_s, s), c_s), a_res) for s in shifts])
        partial_p = float((1 + np.sum(null_partial >= partial)) / (1 + len(shifts)))
    else:
        partial_p = float("nan")
    return SegmentationScore(
        model=trace.model,
        rho=rho,
        rho_p=float((1 + np.sum(null_rho >= rho)) / (1 + len(shifts))),
        hit=hit,
        hit_p=float((1 + np.sum(null_hit >= hit)) / (1 + len(shifts))),
        n_boundaries=k,
        partial=partial,
        partial_p=partial_p,
        controls=tuple(c.model for c in ctl),
    )


def score_table(scores: list[SegmentationScore]) -> str:
    head = f"{'model':34s} {'rho':>6s} {'p':>6s} {'hit':>6s} {'p':>6s} {'partial':>7s} {'p':>6s}"
    rows = [
        f"{s.model:34s} {s.rho:6.3f} {s.rho_p:6.4f} {s.hit:6.2f} {s.hit_p:6.4f}"
        f" {s.partial:7.3f} {s.partial_p:6.4f}"
        for s in scores
    ]
    return "\n".join([head, *rows])


def as_dicts(scores: list[SegmentationScore]) -> list[dict]:
    return [asdict(s) for s in scores]


# EM-LLM's boundary rule (Fountas et al., ICLR 2025; github em-llm/EM-LLM-model)

EMLLM_GAMMA = 1.0  # surprisal_threshold_gamma in the repo's configs
EMLLM_WINDOW = 4096  # n_local: how many earlier values the mean and spread come from
EMLLM_MIN_GAP = 8  # min_block_size, in values (tokens)


def emllm_boundaries(
    value: NDArray[np.floating],
    gamma: float = EMLLM_GAMMA,
    window: int = EMLLM_WINDOW,
    min_gap: int = EMLLM_MIN_GAP,
) -> NDArray[np.intp]:
    """Indices where a value exceeds the mean plus `gamma` standard deviations of the `window`
    values before it, as EM-LLM cuts episodes from token surprisal. Its shipped configs turn the
    similarity refinement off, so this is the rule as run by default. A boundary closer than
    `min_gap` values to the previous one is skipped (EM-LLM's minimum block size)."""
    v = np.asarray(value, dtype=np.float64)
    out: list[int] = []
    for i in range(2, len(v)):
        past = v[max(0, i - window) : i]
        past = past[np.isfinite(past)]
        if len(past) < max(2, min_gap) or not np.isfinite(v[i]):
            continue
        if v[i] > past.mean() + gamma * past.std() and (not out or i - out[-1] >= min_gap):
            out.append(i)
    return np.array(out, dtype=np.intp)


@dataclass(frozen=True)
class BoundaryScore:
    model: str
    n_predicted: int
    n_human: int
    recall: float
    precision: float
    f1: float
    f1_p: float


def _f1(pred: NDArray[np.float64], human: NDArray[np.float64]) -> tuple[float, float, float]:
    r = peak_hit_rate(pred, human, TOLERANCE)
    p = peak_hit_rate(human, pred, TOLERANCE) if len(pred) else 0.0
    f = 0.0 if r + p == 0 else 2 * r * p / (r + p)
    return r, p, f


def score_boundaries(
    model: str,
    predicted: NDArray[np.floating],
    boundaries: NDArray[np.floating],
    *,
    start: float,
    end: float,
    seed: int = 0,
) -> BoundaryScore:
    """Recall, precision and F1 of predicted boundary times against human ones (within
    TOLERANCE), with a p-value for F1 from circular shifts of the predicted times in the span."""
    pred = np.asarray(predicted, dtype=np.float64)
    pred = pred[(pred >= start) & (pred < end)]
    human = np.asarray(boundaries, dtype=np.float64)
    human = human[(human >= start) & (human < end)]
    r, p, f = _f1(pred, human)
    rng = np.random.default_rng(seed)
    span = end - start
    shifts = rng.uniform(MIN_SHIFT, span - MIN_SHIFT, size=N_SHIFTS)
    null = np.array([_f1(np.sort(start + (pred - start + s) % span), human)[2] for s in shifts])
    return BoundaryScore(
        model=model,
        n_predicted=len(pred),
        n_human=len(human),
        recall=r,
        precision=p,
        f1=f,
        f1_p=float((1 + np.sum(null >= f)) / (1 + len(shifts))),
    )


def boundary_table(scores: list[BoundaryScore]) -> str:
    head = f"{'model':34s} {'n':>4s} {'recall':>7s} {'prec':>6s} {'F1':>6s} {'p':>7s}"
    rows = [
        f"{s.model:34s} {s.n_predicted:4d} {s.recall:7.2f} {s.precision:6.2f} {s.f1:6.2f}"
        f" {s.f1_p:7.4f}"
        for s in scores
    ]
    return "\n".join([head, *rows])
