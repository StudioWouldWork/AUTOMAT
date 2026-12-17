"""Vibe-JEPA prototype 1, part 2: where V-JEPA 2's prediction error cuts a film, against the
other streams (shots, picture change, omni, dialogue surprise, loudness).

    uv run python scripts/vjepa_cuts.py CURVES_DIR [CURVES_DIR ...]

Needs CURVES_DIR/vjepa.npz from scripts/vjepa_surprise.py. Prints, per pair of streams, EM-LLM cut
agreement (F1 within 2 s) against a circular-shift null, pooled over the films, and the rank
correlation of the curves; writes CURVES_DIR/vjepa_cuts.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from automat.bench.film import agreement, cuts

STREAMS = ("vjepa", "vjepa_change", "embed", "shot", "omni", "text", "loud")
dirs = [Path(a).expanduser() for a in sys.argv[1:]]
pooled: dict[str, list[tuple[float, float, float]]] = {}
for d in dirs:
    z, v = np.load(d / "curves.npz"), np.load(d / "vjepa.npz")
    curve = {
        "vjepa": v["surprise"], "vjepa_change": v["change"], "embed": z["embed"],
        "shot": z["shot"], "omni": z["omni_speak"], "text": z["text"], "loud": z["loud"],
    }  # fmt: skip
    curve = {k: np.nan_to_num(c, nan=float(np.nanmean(c))) for k, c in curve.items()}
    n = len(z["t"])
    cs = {k: cuts(c) for k, c in curve.items()}
    out = {}
    for i, a in enumerate(STREAMS):
        for b in STREAMS[i + 1 :]:
            f1, null, p = agreement(cs[a], cs[b], n)
            rho = float(spearmanr(curve[a], curve[b]).statistic)  # pyright: ignore
            out[f"{a}|{b}"] = {"f1": f1, "null": null, "p": p, "rho": rho}
            pooled.setdefault(f"{a}|{b}", []).append((f1, null, rho))
    (d / "vjepa_cuts.json").write_text(
        json.dumps({"cuts": {k: c.tolist() for k, c in cs.items()}, "agreement": out}, indent=1)
    )
    print(d.name, {k: len(c) for k, c in cs.items()})
print(f"\n{'pair':20s} {'F1':>5s} {'null':>5s} {'rho':>5s}   (mean over {len(dirs)} films)")
for k, rows in pooled.items():
    f1, null, rho = np.mean(rows, axis=0)
    print(f"{k:20s} {f1:5.2f} {null:5.2f} {rho:5.2f}")
