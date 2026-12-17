"""SLAM from what AUTOMAT sees: build a map of places from JEPA latents alone, then score it
against the true map the RAM knows.

Localisation and mapping at once, the simplest way: walk through a recorded run; each step's
latent either matches a place already on the map (a loop closure: "I have been here") or starts a
new place. Consecutive places are joined by the button pressed, which gives a graph that a
planner could search (latent planning, the topological kind; Savinov et al. 2018).

Scored against the RAM's (map, x, y), on steps outside battles and dialogue:

- precision: of pairs of steps it put at the same place, how many really were at the same place;
- recall: of pairs of steps really at the same place, how many it put together;
- places per true place: how badly it fragments the map;
- route agreement: for random pairs of places, does the shortest route on its graph track the
  true number of steps between them (rank correlation)?

Raw pixels make the baseline. Game Boy screens are drawn exactly, and the camera follows the
player, so the same spot usually gives the same screen: matching pixels is a strong localiser
here. The latent must at least match it, and should beat it where pixels change but the place
does not (an NPC walking by, a menu over the map).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from automat.game.jepa import BATTLE, MAP, TEXT, X, Y, load_runs


@dataclass
class SlamConfig:
    data: str  # one run folder with jepa/ data
    jepa: str = ""  # a jepa.pt; empty runs the pixel baseline only
    # Cosine distance under which two steps count as the same place.
    thresholds: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    pairs: int = 200000
    routes: int = 300
    max_steps: int = 10000  # place matching is quadratic: the first this many steps
    seed: int = 0
    device: str = "auto"


def latents(run: dict[str, np.ndarray], path: str, device: str = "auto") -> np.ndarray:
    """The online encoder's latent for the clip ending at each step (layer-normed)."""
    import torch  # pyright: ignore[reportMissingImports]
    import torch.nn.functional as F  # pyright: ignore[reportMissingImports]

    from automat.game.jepa import build

    ck = torch.load(path, map_location="cpu", weights_only=False)
    latent, k = ck["config"]["latent"], ck["config"].get("context", 1)
    dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    enc, _ = build(latent, k)
    enc(torch.zeros(1, k, 72, 80, dtype=torch.uint8))
    enc.load_state_dict(ck["encoder"])
    enc = enc.to(dev).eval()
    frames = torch.from_numpy(run["frames"]).to(dev)
    n = len(frames)
    offsets = torch.arange(-(k - 1), 1, device=dev)
    out = []
    with torch.no_grad():
        for i in range(0, n, 1024):
            idx = torch.arange(i, min(i + 1024, n), device=dev)
            clip = frames[(idx[:, None] + offsets).clamp(min=0)]
            out.append(F.layer_norm(enc(clip), (latent,)).cpu().numpy())
    return np.concatenate(out)


def pixels(run: dict[str, np.ndarray]) -> np.ndarray:
    f = run["frames"].astype(np.float32)  # (n, 72, 80)
    small = f.reshape(len(f), 36, 2, 40, 2).mean(axis=(2, 4))
    return small.reshape(len(f), -1)


def build_map(vecs: np.ndarray, threshold: float) -> np.ndarray:
    """Incremental place assignment: each vector joins the nearest place within `threshold`
    cosine distance, or starts a new one. Returns a place id per step."""
    v = vecs - vecs.mean(0)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    v = v.astype(np.float32)
    protos = np.zeros_like(v)
    k = 0
    ids = np.empty(len(v), dtype=np.int64)
    for i, x in enumerate(v):
        if k:
            sims = protos[:k] @ x
            j = int(sims.argmax())
            if 1.0 - sims[j] <= threshold:
                ids[i] = j
                continue
        ids[i] = k
        protos[k] = x
        k += 1
    return ids


def score(ids: np.ndarray, truth: np.ndarray, cfg: SlamConfig) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    n = len(ids)
    a, b = rng.integers(n, size=cfg.pairs), rng.integers(n, size=cfg.pairs)
    same_place = truth[a] == truth[b]
    same_node = ids[a] == ids[b]
    precision = float((same_place & same_node).sum() / max(same_node.sum(), 1))
    recall = float((same_place & same_node).sum() / max(same_place.sum(), 1))
    places = {}
    for t, i in zip(truth.tolist(), ids.tolist(), strict=True):
        places.setdefault(t, set()).add(i)
    return {
        "nodes": int(ids.max() + 1),
        "true_places": len(places),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 3),
        "nodes_per_true_place": round(float(np.mean([len(s) for s in places.values()])), 2),
        "route_agreement": route_agreement(ids, truth, cfg),
    }


def _graph(nodes: np.ndarray) -> dict[int, set[int]]:
    g: dict[int, set[int]] = {}
    for u, v in zip(nodes[:-1].tolist(), nodes[1:].tolist(), strict=True):
        if u != v:
            g.setdefault(u, set()).add(v)
    return g


def _bfs(g: dict[int, set[int]], start: int) -> dict[int, int]:
    dist = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in g.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def route_agreement(ids: np.ndarray, truth: np.ndarray, cfg: SlamConfig) -> float | None:
    """Spearman correlation between route lengths on its graph and on the true graph, over
    random pairs of steps whose places both graphs connect."""
    rng = np.random.default_rng(cfg.seed + 1)
    t_ids = np.unique(truth, return_inverse=True)[1]
    g_mine, g_true = _graph(ids), _graph(t_ids)
    mine, true = [], []
    for _ in range(cfg.routes):
        i, j = rng.integers(len(ids), size=2)
        dm, dt = (
            _bfs(g_mine, int(ids[i])).get(int(ids[j])),
            _bfs(g_true, int(t_ids[i])).get(int(t_ids[j])),
        )
        if dm is not None and dt is not None:
            mine.append(dm)
            true.append(dt)
    if len(mine) < 20:
        return None
    rm = np.argsort(np.argsort(mine))
    rt = np.argsort(np.argsort(true))
    return round(float(np.corrcoef(rm, rt)[0, 1]), 3)


def slam(cfg: SlamConfig) -> dict[str, Any]:
    run = load_runs((cfg.data,))[0]
    ram = run["ram"]
    keep = (ram[:, BATTLE] == 0) & (ram[:, TEXT] == 0)  # walking about, nothing over the map
    keep &= np.cumsum(keep) <= cfg.max_steps  # the first max_steps such steps, in order
    truth = ram[:, MAP].astype(np.int64) * 1_000_000 + ram[:, X] * 1000 + ram[:, Y]
    sources: dict[str, np.ndarray] = {"pixels": pixels(run)}
    if cfg.jepa:
        sources["jepa"] = latents(run, cfg.jepa, cfg.device)
    report: dict[str, Any] = {"steps": int(keep.sum())}
    for name, vecs in sources.items():
        rows = []
        for th in cfg.thresholds:
            ids = build_map(vecs[keep], th)
            rows.append({"threshold": th, **score(ids, truth[keep], cfg)})
        report[name] = {"by_threshold": rows, "best_f1": max(rows, key=lambda r: r["f1"])}
    return report


def write(cfg: SlamConfig, out: str | Path) -> dict[str, Any]:
    import json

    report = slam(cfg)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    return report
