"""The keep policy: per episode and per sense, keep what is expected to pay most per token.
(Keep policy, part 2; part 1 is scripts/keep_values.py.)

    uv run python scripts/keep_policy.py CURVES_DIR [CURVES_DIR ...]

1. Noise floor, per sense: the mean plus one sd of what items from another film "saved". Only
   gain above it counts (noisy_tv_pays_no_fun: never store what pays only as noise does).
2. Expected worth: a ridge rule per sense, trained on the other films (leave one film out), from
   features known when the item is stored (none look at the future).
3. Calibration first: the rule's held-out predictions against measured worth, in quintiles. The
   keep rule is only trusted where it is calibrated; a negative average gain for kept items is a
   calibration alarm (keeping_a_memory_never_hurts_on_average holds for calibrated predictions).
4. Keep: items whose predicted floor-subtracted worth is positive, by worth per token, until the
   token budget is full.
5. Recall gauge (Duet for One's past-self slot): the running mean, over the sessions so far, of
   how much the policy's memory saved on the whole session (surprise with memory minus without).
   When it is not positive, recall nothing for the next session.

Compared at equal token budgets with random episodes (words), the latest lines (words), the same
rule restricted to words, and an oracle that knows each item's measured worth. Each memory is
read once with the session (MiniCPM-o's language model) and scored on carried words.

Writes CURVES_DIR/keep_policy.json for each film and prints the tables.
"""

import json
import sys
from pathlib import Path

import numpy as np

from automat.bench.carryover import carried_mask
from automat.bench.keep import B_WORDS, HEAD, SESSION, TAIL, Film, states, token_idx
from automat.bench.omni_memory import OmniReader, state_slices

BUDGETS = (300, 800)
FEATURES = ["age", "seconds", "n_words", "speech", "names", "recurring", "text_bits", "omni",
            "embed", "loud", "tokens", "arousal", "valence", "valence_prev"]  # fmt: skip
RIDGE = 1.0

dirs = [Path(a).expanduser() for a in sys.argv[1:]]
rows = {d.name: json.loads((d / "keep_values.json").read_text()) for d in dirs}
# words, audio, frame, and state if scripts/keep_state.py has run
SENSES = tuple(s for s in ("words", "audio", "frame", "state")
               if any(r["sense"] == s for rs in rows.values() for r in rs))  # fmt: skip
# Vibe-JEPA prototype 1 (scripts/vjepa_surprise.py): each episode's V-JEPA 2 embedding (mean
# over its seconds, centred on the film's mean so that cosines spread), its mean prediction error,
# and its novelty: 1 - the largest cosine to any earlier episode (known when it is stored).
VJEPA = all((d / "vjepa.npz").exists() for d in dirs)
ep_emb: dict[str, np.ndarray] = {}
sec_emb: dict[str, np.ndarray] = {}
if VJEPA:
    FEATURES += ["vjepa", "novelty"]
for d in dirs:  # arousal and valence from the surprise curves (Film.affect)
    fa = Film(d, frames=False)
    aff = [fa.affect(i) for i in range(len(fa.eps))]
    if VJEPA:
        v = np.load(d / "vjepa.npz")
        e = v["emb"].astype(np.float32)
        e -= e.mean(0)
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        sec_emb[d.name] = e
        ee = np.stack([e[a:b].mean(0) for a, b in fa.eps])
        ee /= np.linalg.norm(ee, axis=1, keepdims=True) + 1e-9
        ep_emb[d.name] = ee
        sim = ee @ ee.T
        vs = np.nan_to_num(v["surprise"], nan=float(np.nanmean(v["surprise"])))
        for i, (a, b) in enumerate(fa.eps):
            aff[i]["vjepa"] = float(vs[a:b].mean())
            aff[i]["novelty"] = 1.0 - float(sim[i, :i].max()) if i else 1.0
    for r in rows[d.name]:
        if not r["null"]:
            r.update(aff[r["ep"]])


def floor_of(rs: list[dict]) -> dict[str, float]:
    out = {}
    for s in SENSES:
        g = np.array([r["gain"] for r in rs if r["null"] and r["sense"] == s])
        out[s] = float(g.mean() + g.std()) if len(g) else 0.0
    return out


def fit(rs: list[dict], sense: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([[r[f] for f in FEATURES] for r in rs if not r["null"] and r["sense"] == sense])
    y = np.array([r["gain"] for r in rs if not r["null"] and r["sense"] == sense])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    xz = np.c_[np.ones(len(x)), (x - mu) / sd]
    w = np.linalg.solve(xz.T @ xz + RIDGE * np.eye(xz.shape[1]), xz.T @ y)
    return w, mu, sd


def predict(model, r: dict) -> float:
    w, mu, sd = model
    return float(w @ np.r_[1.0, (np.array([r[f] for f in FEATURES]) - mu) / sd])


# 1-3: floors, held-out predictions, calibration
floors, preds = {}, {}
for name in rows:
    train = [r for n, rs in rows.items() if n != name for r in rs]
    floors[name] = floor_of(rows[name] if len(rows) == 1 else train)

    def has(rs: list[dict], s: str) -> bool:
        return sum(1 for r in rs if not r["null"] and r["sense"] == s) > len(FEATURES)

    models = {s: fit(train if has(train, s) else rows[name], s) for s in SENSES}
    for r in rows[name]:
        if not r["null"]:
            r["pred"] = predict(models[r["sense"]], r)
            r["worth"] = r["pred"] - floors[name][r["sense"]]
calib = {}
for s in SENSES:
    rs = [r for n in rows for r in rows[n] if not r["null"] and r["sense"] == s]
    p = np.array([r["pred"] for r in rs])
    y = np.array([r["gain"] for r in rs])
    q = np.quantile(p, [0, 0.2, 0.4, 0.6, 0.8, 1])
    bins = [(float(p[(p >= a) & (p <= b)].mean()), float(y[(p >= a) & (p <= b)].mean()))
            for a, b in zip(q[:-1], q[1:], strict=True)]  # fmt: skip
    slope = float(np.polyfit(p, y, 1)[0])
    calib[s] = {"bins": bins, "slope": slope, "r": float(np.corrcoef(p, y)[0, 1]), "n": len(rs)}
print("calibration (held-out predicted vs measured bits saved, quintiles):")
for s, c in calib.items():
    b = "  ".join(f"{pp:+.1f}->{yy:+.1f}" for pp, yy in c["bins"])
    print(f"  {s:6s} slope {c['slope']:.2f} r {c['r']:.2f} n {c['n']}  {b}")
print("floors (bits):", {n: {s: round(v, 2) for s, v in f.items()} for n, f in floors.items()})

print("affect: floor-subtracted bits saved per 100 tokens, by arousal x valence (median splits)")
affect_table = {}
for s in SENSES:
    rs = [(n, r) for n in rows for r in rows[n] if not r["null"] and r["sense"] == s]
    y = np.array([100 * (r["gain"] - floors[n][s]) / max(r["tokens"], 1) for n, r in rs])
    a = np.array([r["arousal"] for _, r in rs])
    v = np.array([r["valence"] for _, r in rs])
    vp = np.array([r["valence_prev"] for _, r in rs])
    cell = {}
    for an, am in (("high", a > np.median(a)), ("low", a <= np.median(a))):
        for vn, vm in (("pos", v > np.median(v)), ("neg", v <= np.median(v))):
            m = am & vm
            cell[f"{an} arousal, {vn} valence"] = (float(y[m].mean()), int(m.sum()))
    corr = {k: float(np.corrcoef(x, y)[0, 1]) for k, x in
            (("arousal", a), ("valence", v), ("valence_prev", vp))}  # fmt: skip
    affect_table[s] = {"cells": cell, "r": corr}
    print(f"  {s:6s} r " + " ".join(f"{k} {c:+.2f}" for k, c in corr.items()))
    for k, (m, n) in cell.items():
        print(f"         {k:26s} {m:+.2f}  (n {n})")


# 4-5: memories per policy and budget, read jointly
def greedy(cands: list[dict], key, budget: int) -> list[dict]:
    kept, used = [], 0
    for r in sorted(cands, key=key, reverse=True):
        if used + r["tokens"] <= budget:
            kept.append(r)
            used += r["tokens"]
    return sorted(kept, key=lambda r: (r["ep"], SENSES.index(r["sense"])))


reader = OmniReader()
tok = reader.tok
summary: dict[tuple[str, int], list[float]] = {}
covers: dict[tuple[str, int], list[float]] = {}


def diverse(cands: list[dict], emb: np.ndarray, budget: int) -> list[dict]:
    """Greedy by worth per token, each candidate's worth scaled by 1 - its largest cosine (if
    positive) to the episodes already kept: a second item of the same scene pays less."""
    kept: list[dict] = []
    used = 0
    left = list(cands)
    while left:

        def eff(r: dict) -> float:
            red = max((float(emb[r["ep"]] @ emb[k["ep"]]) for k in kept), default=0.0)
            return r["worth"] * (1 - max(red, 0.0)) / max(r["tokens"], 1)

        best = max(left, key=eff)
        left.remove(best)
        if used + best["tokens"] <= budget and eff(best) > 0:
            kept.append(best)
            used += best["tokens"]
    return sorted(kept, key=lambda r: (r["ep"], SENSES.index(r["sense"])))


for d in dirs:
    f = Film(d)
    st, where, sink = states(reader, f) if "state" in SENSES else ([], {}, None)
    rng = np.random.default_rng(0)
    out = []
    gauge: dict[int, list[float]] = {b: [] for b in BUDGETS}
    for s in sorted({r["session"] for r in rows[d.name]}):
        b_w = f.session_words(s)[:B_WORDS]
        b_text = " ".join(b_w)
        seen = [w.text for w in f.words if w.start < s * SESSION]
        carried = carried_mask(seen, b_w)
        cands = [r for r in rows[d.name] if r["session"] == s and not r["null"]]
        base, base_tok = reader.word_bits([HEAD, TAIL], b_text)
        ok = carried & np.isfinite(base)
        for budget in BUDGETS:
            recent, used = [], 0
            for w in reversed(seen):  # the latest lines, up to the budget in tokens
                n = len(tok(" " + w, add_special_tokens=False)["input_ids"])
                if used + n > budget:
                    break
                recent.insert(0, w)
                used += n
            words_c = [r for r in cands if r["sense"] == "words"]
            keep = greedy([r for r in cands if r["worth"] > 0],
                          lambda r: r["worth"] / max(r["tokens"], 1), budget)  # fmt: skip
            policies = {
                "recent": [" ".join(recent)],
                "random": greedy(words_c, lambda r, _g=rng: _g.random(), budget),
                "words-rule": greedy([r for r in words_c if r["worth"] > 0],
                                     lambda r: r["worth"] / max(r["tokens"], 1), budget),
                "keep": keep,
                "oracle": greedy([r for r in cands if r["gain"] > floors[d.name][r["sense"]]],
                                 lambda r: r["gain"] / max(r["tokens"], 1), budget),
            }  # fmt: skip
            g = gauge[budget]
            policies["keep+gauge"] = keep if (not g or np.mean(g) > 0) else []
            if VJEPA:  # the same rule, with redundancy in V-JEPA space discounted (MMR-style)
                policies["keep+diverse"] = diverse(
                    [r for r in cands if r["worth"] > 0], ep_emb[d.name], budget
                )
            for pol, mem in policies.items():
                if pol == "recent":
                    parts, past = mem, None
                else:
                    parts = [f.item(r["ep"], r["sense"]) for r in mem if r["sense"] != "state"]
                    kept = [token_idx(st, where, f, r["ep"]) for r in mem if r["sense"] == "state"]
                    past = None
                    if kept:
                        sl = [sink, *((st[si][0], idx) for si, idx in kept)]
                        n_kept = sum(len(idx) for _, idx in sl)
                        past = (state_slices(sl), n_kept, st[s][2])
                bits, mtok = reader.word_bits([HEAD, *parts, TAIL], b_text, past=past)
                saved = base[ok] - bits[ok]
                if pol == "keep":  # the gauge: what memory did for the whole session
                    fin = np.isfinite(base) & np.isfinite(bits)
                    g.append(float((base[fin] - bits[fin]).mean()))
                cover = None
                if VJEPA:  # how well the memory's scenes cover the coming session's picture
                    if pol == "recent":
                        seen_w = [w for w in f.words if w.start < s * SESSION]
                        t_lo = seen_w[len(seen_w) - len(recent)].start if recent else s * SESSION
                        eps_k = [i for i, e in enumerate(f.eps)
                                 if f.t1(e) > t_lo and f.t0(e) < s * SESSION]  # fmt: skip
                    else:
                        eps_k = sorted({r["ep"] for r in mem})
                    lo_s, hi_s = s * SESSION, min((s + 1) * SESSION, len(sec_emb[d.name]))
                    if eps_k:
                        cs = sec_emb[d.name][lo_s:hi_s] @ ep_emb[d.name][eps_k].T
                        cover = float(cs.max(1).mean())
                rec = {
                    "film": d.name, "session": s, "budget": budget, "policy": pol,
                    "tokens": mtok - base_tok, "saved_carried": float(saved.mean()),
                    "n_carried": int(ok.sum()), "picture_cover": cover,
                    "chosen": [] if pol == "recent" else
                    [{"ep": r["ep"], "sense": r["sense"], "tokens": r["tokens"],
                      "gain": r["gain"], "worth": r.get("worth"), "speech": r["speech"],
                      "arousal": r["arousal"], "valence": r["valence"],
                      "t": round(f.t0(f.eps[r["ep"]]), 1),
                      "words": (f.item(r["ep"], "words") or "")[:160]} for r in mem],
                }  # fmt: skip
                out.append(rec)
                summary.setdefault((pol, budget), []).append(rec["saved_carried"])
                if cover is not None:
                    covers.setdefault((pol, budget), []).append(cover)
        print(d.name, "session", s, flush=True)
    kept_gain = [r["gain"] for r in rows[d.name] if not r["null"] and r.get("worth", 0) > 0]
    (d / "keep_policy.json").write_text(json.dumps({
        "floors": floors[d.name], "calibration": calib, "affect": affect_table,
        "results": out,
        "mean_gain_of_keepable": float(np.mean(kept_gain)) if kept_gain else None,
    }, indent=1))  # fmt: skip

boot = np.random.default_rng(1)
for budget in BUDGETS:
    print(f"\nbudget {budget} tokens: bits saved per carried word (95% CI over film x session)")
    for pol in ("recent", "random", "words-rule", "keep", "keep+gauge", "keep+diverse", "oracle"):
        if (pol, budget) not in summary:
            continue
        v = np.array(summary[(pol, budget)])
        bs = [boot.choice(v, len(v)).mean() for _ in range(2000)]
        print(f"  {pol:11s} {v.mean():5.2f} [{np.percentile(bs, 2.5):.2f}, "
              f"{np.percentile(bs, 97.5):.2f}]")  # fmt: skip
    for pol in ("recent", "random", "words-rule", "keep", "keep+diverse", "oracle"):
        if (pol, budget) in covers:
            print(f"  picture cover, {pol:11s} {np.mean(covers[(pol, budget)]):.3f}")
