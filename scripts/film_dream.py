"""Dreaming that learns its own memory settings, carried through whole films.

    uv run python scripts/film_dream.py CURVES_DIR [CURVES_DIR ...]

Each CURVES_DIR needs curves.npz, words.json, vjepa.npz (scripts/vjepa_surprise.py) and every
film's keep_values.json (scripts/keep_values.py, for the worth rule). The film runs in SESSION-s
sessions. Between sessions the robot dreams: it rebuilds its memory from *everything* heard so
far (not just the last two sessions: a feature film is a long-context task) under a context of C
tokens, then reads the next session with only that memory in front of it. Score: bits saved per
carried word, as in docs/keep_policy.md.

A memory setting theta is:

- `gap`: episode size, the EM-LLM min gap on the omni curve (4, 8 or 16 s);
- `epi`: the episodic share of the context; the rest is semantic (1, 2/3, 1/3, 0);
- `tau`: the merge threshold, the V-JEPA cosine (film-centred) above which episodes merge into
  one semantic memory (0.4 or 0.6);
- `nowak`: whether a semantic memory must pass the error threshold to survive the night.

Episodic memories are episodes' words, ranked by the worth rule (ridge on the keep_values
features, trained on the other films) per token. Semantic memories are clusters of look-alike
episodes (average linkage in V-JEPA space), each a gist: the cluster's lines that carry its
recurring names and words, up to SEM_TOKENS, ranked by the members' summed worth.

How the selection follows the Lean results:

- keeping_a_memory_never_hurts_on_average: an item is admitted only if its predicted worth,
  floor-subtracted, is positive.
- noisy_tv_pays_no_fun: a setting's gain is counted above a noise floor, the same reading with a
  memory of the same size made of another film's episodes.
- memory_survives_below_threshold / memory_fades_above_threshold (Nowak's error threshold): a
  semantic memory that is rewritten each night survives only while L * u < log A, with A its
  worth per token over the average candidate's, u the share of its words the rewrite changed
  (1 - Jaccard against the same cluster's gist the night before), L its length in 50-token units.
- the Duet for One recall gauge: per setting, the running mean of what its memory saved on the
  sessions so far; the dreamer recalls nothing when it is not positive.

Dreaming picks theta for the next session from the settings' scores on the sessions already
lived (a replay of the past with each setting, so nothing it picks has seen the future), per
context size. Compared with the hand setting (gap 8, episodic only), the best fixed setting in
hindsight, and the latest lines.

Writes CURVES_DIR/dream.json (every setting's score per session and context size, the dreamer's
picks and its final memories) and prints the tables.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from automat.bench.carryover import carried_mask, norm
from automat.bench.film import cuts, episodes, words_in
from automat.bench.keep import B_WORDS, HEAD, SESSION, TAIL, Film
from automat.bench.omni_memory import OmniReader
from automat.bench.store import lines_of

CONTEXTS = (300, 800, 2000)
GAPS, EPIS, TAUS, NOWAKS = (4, 8, 16), (1.0, 2 / 3, 1 / 3, 0.0), (0.4, 0.6), (True, False)
REWRITE = (
    "These are lines you heard in one recurring scene of a film you are watching. Write your own "
    "short notes on it, at most 60 words: who is there, how they relate, what they want, what "
    "happened. Keep the names."
)
UPDATE = (
    "These are your notes on one recurring scene of a film you are watching, and lines from it "
    "you heard since. Rewrite your notes, at most 60 words: who is there, how they relate, what "
    "they want, what happened. Keep the names."
)
SEM_TOKENS, NOWAK_UNIT = 120, 50
FEATURES = ["age", "seconds", "n_words", "speech", "names", "recurring", "text_bits", "omni",
            "embed", "loud", "tokens"]  # fmt: skip
# (gap, epi, tau, nowak, gist, sheet): gist "copy" (the cluster's own lines) or "rewrite" (the
# model's own notes, rewritten each night from last night's notes and the new lines); sheet is the
# share of the context given to character stat sheets
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", type=Path)
ap.add_argument("--grid", choices=("base", "v2"), default="base")
args = ap.parse_args()
if args.grid == "base":
    SETTINGS = [(g, 1.0, 0.6, False, "copy", 0.0) for g in GAPS] + [
        (*t, "copy", 0.0) for t in itertools.product(GAPS, [e for e in EPIS if e < 1], TAUS, NOWAKS)
    ]
    OUT = "dream.json"
else:  # one episode size and merge threshold (the best at 800 tokens), the new memory kinds
    SETTINGS = [(16, 1.0, 0.6, False, "copy", sh) for sh in (0.0, 0.25)] + [
        (16, e, 0.6, nw, g, sh)
        for e, nw, g, sh in itertools.product((2 / 3, 1 / 3, 0.0), NOWAKS, ("copy", "rewrite"),
                                              (0.0, 0.25))
    ] + [(16, 0.0, 0.6, False, "copy", 1.0)]  # fmt: skip
    OUT = "dream_v2.json"
dirs = [d.expanduser() for d in args.dirs]
reader = OmniReader()
tok = reader.tok


def n_tok(text: str) -> int:
    return len(tok(" " + text, add_special_tokens=False)["input_ids"])


# The worth rule, per film trained on the other films' words rows (as in keep_policy).
rows = {d.name: json.loads((d / "keep_values.json").read_text()) for d in dirs}


def fit(rs: list[dict]):
    x = np.array([[r[f] for f in FEATURES] for r in rs])
    y = np.array([r["gain"] for r in rs])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    xz = np.c_[np.ones(len(x)), (x - mu) / sd]
    w = np.linalg.solve(xz.T @ xz + np.eye(xz.shape[1]), xz.T @ y)
    floor = np.array(
        [r["gain"] for n in rows for r in rows[n] if r["null"] and r["sense"] == "words"]
    )
    return w, mu, sd, float(floor.mean() + floor.std())


def words_rows(name: str | None) -> list[dict]:
    return [r for n, rs in rows.items() if n != name for r in rs
            if not r["null"] and r["sense"] == "words"]  # fmt: skip


def recut(f: Film, gap: int) -> None:
    f.eps = episodes(cuts(f.omni, min_gap=gap), 0, len(f.grid))
    f.ep_words = [words_in(f.words, f.grid, e) for e in f.eps]
    f.session_of_ep = [min(int(f.t0(e) // SESSION), f.n_sessions - 1) for e in f.eps]


def ep_embeddings(f: Film, sec: np.ndarray) -> np.ndarray:
    e = np.stack([sec[a:b].mean(0) for a, b in f.eps])
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def key_of(theta) -> str:
    gap, epi, tau, nowak, gist, sheet = theta
    k = f"gap{gap} epi{epi:.2f} tau{tau} {'nowak' if nowak else 'free'}"
    return k + (" rewrite" if gist == "rewrite" else "") + (f" sheet{sheet:.2f}" if sheet else "")


def generate(prompt: str) -> str:
    import torch  # pyright: ignore[reportMissingImports]

    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  enable_thinking=False, return_tensors="pt")  # fmt: skip
    ids = ids.to(reader.model.device)
    with torch.inference_mode():
        out = reader.model.llm.generate(ids, max_new_tokens=110, do_sample=False)
    return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()


# rewritten gists, per cluster key: [(members, text, drift)], in the order the nights made them
REWRITES: dict[str, list[tuple[frozenset, str, float]]] = {}


def rewritten(key: str, mem: list[int], ml_of) -> tuple[str, float]:
    """Tonight's notes for a cluster: unchanged if its members are, else last night's notes
    rewritten with the new members' lines (or written fresh). Returns (text, drift u)."""
    hist = REWRITES.setdefault(key, [])
    fm = frozenset(mem)
    for m, text, u in hist:
        if m == fm:
            return text, u
    if hist:
        old_m, old, _ = hist[-1]
        new = ml_of([i for i in mem if i not in old_m])
        if not new:
            hist.append((fm, old, 0.0))
            return old, 0.0
        text = generate(f"{UPDATE}\n\nYour notes:\n{old}\n\nLines heard since:\n{new}")
        a, b = {norm(x) for x in old.split()}, {norm(x) for x in text.split()}
        u = 1 - len(a & b) / max(len(a | b), 1)
    else:
        text, u = generate(f"{REWRITE}\n\nLines:\n{ml_of(mem)}"), 0.0
    hist.append((fm, text, u))
    return text, u


class Sheets:
    """Character stat sheets, kept online: after every episode, each name heard in it gets its
    count, its time span, who it was heard with, the running mean mood of its episodes (arousal
    and valence, Film.affect) and its latest line. At night they are pruned (names heard fewer
    than 3 times are dropped) and written out, most-heard first."""

    def __init__(self) -> None:
        self.n: dict[str, int] = {}
        self.first: dict[str, float] = {}
        self.last: dict[str, float] = {}
        self.co: dict[str, dict[str, int]] = {}
        self.aro: dict[str, float] = {}
        self.val: dict[str, float] = {}
        self.line: dict[str, str] = {}
        self.eps: dict[str, int] = {}

    def update(self, ep_lines: list, aff: dict[str, float]) -> None:
        here = [n for ln in ep_lines for n in ln.names]
        for n in set(here):
            self.n[n] = self.n.get(n, 0) + here.count(n)
            self.first.setdefault(n, ep_lines[0].start)
            self.last[n] = ep_lines[-1].start
            co = self.co.setdefault(n, {})
            for o in set(here) - {n}:
                co[o] = co.get(o, 0) + 1
            self.eps[n] = self.eps.get(n, 0) + 1  # running means over the episodes it is in
            w = 1 / self.eps[n]
            self.aro[n] = self.aro.get(n, 0.0) + w * (aff["arousal"] - self.aro.get(n, 0.0))
            self.val[n] = self.val.get(n, 0.0) + w * (aff["valence_prev"] - self.val.get(n, 0.0))
            said = [ln.text for ln in ep_lines if n in ln.names]
            self.line[n] = " ".join(said[-1].split()[:16])

    def write(self) -> list[str]:
        out = []
        for n in sorted(self.n, key=self.n.get, reverse=True):  # pyright: ignore
            if self.n[n] < 3:
                continue
            co = sorted(((c, o) for o, c in self.co.get(n, {}).items() if self.n.get(o, 0) >= 3),
                        reverse=True)[:3]  # fmt: skip
            mood = "tense" if self.aro[n] > 0.15 else "calm" if self.aro[n] < -0.15 else "even"
            turn = "settling" if self.val[n] > 0.1 else "rising" if self.val[n] < -0.1 else ""
            out.append(
                f"{n}: heard {self.n[n]} times, minutes {self.first[n] / 60:.0f}-"
                f"{self.last[n] / 60:.0f}; with "
                + ", ".join(f"{o} {c}" for c, o in co)
                + f'; scenes {mood}{" and " + turn if turn else ""}; last: "{self.line[n]}"'
            )
        return out


def build(f, s, theta, C, model, emb, lines, prev_gist, nowak_log, sheet_lines=()):
    """The memory for session s under setting theta and context C: (text, gists by cluster key)."""
    gap, epi, tau, nowak, gist_mode, sheet = theta
    w, mu, sd, floor = model
    sheet_items, st_used = [], 0
    for ln in sheet_lines:  # the stat sheets take their share first
        t = n_tok(ln)
        if st_used + t > int(C * sheet):
            break
        sheet_items.append(ln)
        st_used += t
    C = C - st_used
    seen = [x.text for x in f.words if x.start < s * SESSION]
    counts: dict[str, int] = {}
    for x in seen:
        counts[norm(x)] = counts.get(norm(x), 0) + 1
    names = {n for ln in lines if ln.start < s * SESSION for n in ln.names}
    past = [i for i in range(len(f.eps)) if f.session_of_ep[i] < s and f.ep_words[i]]
    if not past:
        return "\n".join(sheet_items), {}
    worth, toks = {}, {}
    for i in past:
        ft = f.features(i, s, counts, names)
        ft["age"] = min(ft["age"], 2)  # the rule was trained on ages 1 and 2
        text = " ".join(f.words[j].text for j in f.ep_words[i])
        toks[i] = n_tok(text)
        ft["tokens"] = toks[i]
        pred = float(w @ np.r_[1.0, (np.array([ft[k] for k in FEATURES]) - mu) / sd])
        worth[i] = pred - floor  # floor-subtracted: only what beats another film's episodes
    items: list[tuple[float, int, str]] = []  # (time, tokens, text)
    budget_epi = int(C * epi)
    used = 0
    for i in sorted(past, key=lambda i: worth[i] / max(toks[i], 1), reverse=True):
        if worth[i] <= 0:  # keeping_a_memory_never_hurts_on_average: only what pays on average
            break
        if used + toks[i] <= budget_epi:
            items.append((f.t0(f.eps[i]), toks[i],
                          " ".join(f.words[j].text for j in f.ep_words[i])))  # fmt: skip
            used += toks[i]
    gists: dict[str, set[str]] = {}
    if epi < 1 and len(past) > 1:
        e = emb[past]
        lab = fcluster(linkage(e, "average", metric="cosine"), 1 - tau, "distance")
        mean_wpt = np.mean([max(worth[i], 0) / max(toks[i], 1) for i in past]) + 1e-9
        clusters = []
        for c in set(lab):
            mem = [past[k] for k in np.flatnonzero(lab == c)]
            if len(mem) < 2:
                continue
            key = str(min(mem))  # the cluster's first episode names it from night to night
            value = sum(max(worth[i], 0) for i in mem)
            if value <= 0:
                continue
            ml = [ln for ln in lines if any(f.t0(f.eps[i]) <= ln.start < f.t1(f.eps[i])
                                            for i in mem)]  # fmt: skip
            score = [sum(1 for n in ln.names if n in names)
                     + sum(1 for x in set(map(norm, ln.text.split())) if counts.get(x, 0) >= 3
                           and len(x) >= 4) for ln in ml]  # fmt: skip
            gist, gt, seen_l = [], 0, set()
            for k in np.argsort(score)[::-1]:
                t = n_tok(ml[k].text)
                if ml[k].text in seen_l or gt + t > SEM_TOKENS:
                    continue
                gist.append(ml[k])
                seen_l.add(ml[k].text)
                gt += t
            if not gist:
                continue
            gist.sort(key=lambda ln: ln.start)
            text = " ".join(ln.text for ln in gist)
            words = {norm(x) for x in text.split()}
            old = prev_gist.get(key)
            gists[key] = words  # tomorrow's rewrite is measured against tonight's, kept or not
            u = 1 - len(words & old) / len(words | old) if old else 0.0
            if gist_mode == "rewrite":

                def ml_of(eps_, _ml=ml, _sc=score):
                    """The lines of these episodes that carry names and recurring words."""
                    sel = [
                        k
                        for k in np.argsort(_sc)[::-1]
                        if any(f.t0(f.eps[i]) <= _ml[k].start < f.t1(f.eps[i]) for i in eps_)
                    ]
                    picked, n_w = [], 0
                    for k in sel:
                        if n_w > 250:
                            break
                        picked.append(k)
                        n_w += len(_ml[k].text.split())
                    return " ".join(_ml[k].text for k in sorted(picked))  # fmt: skip

                text, u = rewritten(f"{gap}/{tau}/{key}", mem, ml_of)
                gt = n_tok(text)
            if nowak:  # Nowak's error threshold: survive the rewrite only while L*u < log A
                a = (value / gt) / mean_wpt
                ok = a > 0 and (gt / NOWAK_UNIT) * u < np.log(a)
                nowak_log.append({"session": s, "key": key, "A": a, "u": u, "L": gt / NOWAK_UNIT,
                                  "survives": bool(ok), "gist": gist_mode})  # fmt: skip
                if not ok:
                    continue
            clusters.append((value / gt, gt, min(f.t0(f.eps[i]) for i in mem), text))
        used_s = 0
        for _, gt, t0, text in sorted(clusters, reverse=True):
            if used_s + gt <= C - used:
                items.append((t0, gt, text))
                used_s += gt
    items.sort()
    return "\n".join([*sheet_items, *(t for _, _, t in items)]), gists


out_all = {}
boot = np.random.default_rng(1)
for fi, d in enumerate(dirs):
    f = Film(d, frames=False)
    other = Film(dirs[(fi + 1) % len(dirs)], frames=False) if len(dirs) > 1 else None
    model = fit(words_rows(d.name if len(dirs) > 1 else None))
    sec = np.load(d / "vjepa.npz")["emb"].astype(np.float32)
    sec -= sec.mean(0)
    lines = lines_of(f.words)
    sessions = [s for s in range(1, f.n_sessions) if len(f.session_words(s)) >= 50]
    score: dict[str, dict[int, dict[int, float]]] = {}  # setting -> C -> session -> saved
    floors: dict[int, dict[int, float]] = {C: {} for C in CONTEXTS}
    recent: dict[int, dict[int, float]] = {C: {} for C in CONTEXTS}
    nowak_log: list[dict] = []
    finals: dict[str, dict[int, str]] = {}
    base_cache = {}
    for s in sessions:
        b_w = f.session_words(s)[:B_WORDS]
        b_text = " ".join(b_w)
        seen = [x.text for x in f.words if x.start < s * SESSION]
        ok = carried_mask(seen, b_w)
        base, bt = reader.word_bits([HEAD, TAIL], b_text)
        ok &= np.isfinite(base)
        base_cache[s] = (b_text, base, bt, ok)
        for C in CONTEXTS:
            r, used = [], 0
            for x in reversed(seen):
                t = n_tok(x)
                if used + t > C:
                    break
                r.insert(0, x)
                used += t
            bits, _ = reader.word_bits([HEAD, " ".join(r), TAIL], b_text)
            recent[C][s] = float((base[ok] - bits[ok]).mean())
            if other is not None:  # the floor: as many tokens of another film's episodes
                rng = np.random.default_rng(1000 * fi + s)
                parts, used = [], 0
                for j in rng.permutation(len(other.eps)):
                    text = " ".join(other.words[k].text for k in other.ep_words[j])
                    t = n_tok(text) if text else 0
                    if text and used + t <= C:
                        parts.append(text)
                        used += t
                    if used > 0.9 * C:
                        break
                bits, _ = reader.word_bits([HEAD, "\n".join(parts), TAIL], b_text)
                floors[C][s] = float((base[ok] - bits[ok]).mean())
        print(f"{d.name} session {s}: baselines", flush=True)
    for gap in GAPS:
        if not any(t[0] == gap for t in SETTINGS):
            continue
        recut(f, gap)
        emb = ep_embeddings(f, sec)
        sheets, snap, done_ep = Sheets(), {}, 0  # stat sheets, updated after every episode
        for s in sessions:
            while done_ep < len(f.eps) and f.session_of_ep[done_ep] < s:
                a_, b_ = f.t0(f.eps[done_ep]), f.t1(f.eps[done_ep])
                el = [ln for ln in lines if a_ <= ln.start < b_]
                if el:
                    sheets.update(el, f.affect(done_ep))
                done_ep += 1
            snap[s] = sheets.write()
        sheet_final = snap[sessions[-1]] if sessions else []
        for theta in [t for t in SETTINGS if t[0] == gap]:
            key = key_of(theta)
            score[key] = {C: {} for C in CONTEXTS}
            for C in CONTEXTS:
                prev: dict[str, set[str]] = {}
                for s in sessions:
                    text, prev = build(f, s, theta, C, model, emb, lines, prev,
                                       nowak_log if C == 800 else [], snap[s])  # fmt: skip
                    b_text, base, bt, ok = base_cache[s]
                    bits, _ = reader.word_bits([HEAD, text, TAIL], b_text)
                    score[key][C][s] = float((base[ok] - bits[ok]).mean())
                    finals.setdefault(key, {})[C] = text
            print(f"{d.name} {key} done", flush=True)
    # dreaming: for each session, the setting with the best floor-subtracted mean on the
    # sessions before it (the hand setting before there is any), gated by its recall gauge
    hand = "gap8 epi1.00 tau0.6 free" if args.grid == "base" else "gap16 epi1.00 tau0.6 free"
    picks = {C: {} for C in CONTEXTS}
    dream = {C: {} for C in CONTEXTS}
    for C in CONTEXTS:
        for k, s in enumerate(sessions):
            before = sessions[:k]
            if not before:
                best = hand
            else:
                best = max(score, key=lambda t, _b=before, _c=C: np.mean(
                    [score[t][_c][x] - floors[_c].get(x, 0.0) for x in _b]))  # fmt: skip
            gauge = np.mean([score[best][C][x] for x in before]) if before else 1.0
            picks[C][s] = best
            dream[C][s] = score[best][C][s] if gauge > 0 else 0.0
    out_all[d.name] = {"sessions": sessions, "score": score, "floors": floors, "recent": recent,
                       "picks": picks, "dream": dream, "nowak": nowak_log,
                       "final_memory": {k: v for k, v in finals.items()
                                        if k in set(picks[800].values()) | {hand}
                                        or "rewrite" in k or "sheet" in k},
                       "sheets": sheet_final[:30],
                       "rewrites": {k: [x[1] for x in v] for k, v in REWRITES.items()}}  # fmt: skip
    REWRITES.clear()
    (d / OUT).write_text(json.dumps(out_all[d.name], indent=1))


def pooled(get) -> np.ndarray:
    return np.array([get(o, s) for o in out_all.values() for s in o["sessions"]])


for C in CONTEXTS:
    print(f"\ncontext {C} tokens: bits saved per carried word (95% CI over film x session)")
    names = list(next(iter(out_all.values()))["score"])
    fixed = {t: pooled(lambda o, s, _t=t, _c=C: o["score"][_t][_c][s]) for t in names}
    best_fixed = max(fixed, key=lambda t: fixed[t].mean())
    rows_out = {
        "latest lines": pooled(lambda o, s, _c=C: o["recent"][_c][s]),
        "noise floor": pooled(lambda o, s, _c=C: o["floors"][_c].get(s, np.nan)),
        "hand (episodic only)": fixed[next(k for k in fixed if "epi1.00" in k)],
        "dreaming (learned)": pooled(lambda o, s, _c=C: o["dream"][_c][s]),
        f"best fixed in hindsight ({best_fixed})": fixed[best_fixed],
    }
    for k, v in rows_out.items():
        bs = [np.nanmean(boot.choice(v, len(v))) for _ in range(2000)]
        print(f"  {k:52s} {np.nanmean(v):5.2f} [{np.percentile(bs, 2.5):.2f}, "
              f"{np.percentile(bs, 97.5):.2f}]")  # fmt: skip
    ranked = sorted(fixed, key=lambda t: fixed[t].mean(), reverse=True)
    print("  top settings:", ", ".join(f"{t} {fixed[t].mean():.2f}" for t in ranked[:5]))
    last = [o["picks"][C][o["sessions"][-1]] for o in out_all.values()]
    print("  dreamer's last pick per film:", last)
nl = [x for o in out_all.values() for x in o["nowak"]]
if nl:
    for g in ("copy", "rewrite"):
        x = [r for r in nl if r.get("gist", "copy") == g]
        if x:
            print(f"Nowak threshold, {g} gists (context 800): {sum(r['survives'] for r in x)} of "
                  f"{len(x)} survived a night; median A {np.median([r['A'] for r in x]):.2f}, "
                  f"median u {np.median([r['u'] for r in x]):.2f}, "
                  f"u > 0 in {np.mean([r['u'] > 0 for r in x]):.0%}")  # fmt: skip
