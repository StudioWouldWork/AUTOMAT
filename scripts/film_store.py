"""A memory store carried through a whole film, with a dreaming pass between sessions.

    uv run python scripts/film_store.py CURVES_DIR [CURVES_DIR ...]

Each CURVES_DIR is an output of scripts/film_surprise.py (it needs omni_speak, words.json and
the clip's video). The film is cut into SESSION-second sessions. Before each session after the
first, the next session's dialogue (up to B_WORDS words) is read in a fresh context with only the
store's text in front of it; then the store is rebuilt with that session (see
automat.bench.store for the policies). Scored on carried words: content words heard in an earlier
session and not in the last 100 words. Two budgets.

Scene tags: the middle frame of each omni episode is embedded by MiniCPM-o's vision tower, the
frames are clustered (places the camera returns to), and MiniCPM-o captions each cluster's most
central frame in a few words. Cached in CURVES_DIR/scenes.json.

Writes CURVES_DIR/store.json (scores per session, and every policy's final store) and prints a
table over films x sessions.
"""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from automat.bench.carryover import NOTE_PREFIX, STORY_PREFIX, Reader, carried_mask
from automat.bench.film import Word, cuts, episodes, words_in
from automat.bench.store import (
    Item,
    Store,
    lines_of,
    mention_items,
    rebuild,
    recurring_names,
    render,
    retag,
)
from automat.surprise.text_lm import free_gpu

SESSION, B_WORDS = 600, 1200
BUDGETS = (250, 600)
POLICIES = ("none", "recent", "random", "surprise", "entity", "entity+payoff")
CAPTION = "Where is this scene set? Answer with a short noun phrase of at most six words."
CLUSTER_DISTANCE = 0.35  # cosine distance at which two frames count as different places


def scenes(d: Path, grid: np.ndarray, eps: list[tuple[int, int]]) -> list[str]:
    """A caption per episode: the caption of the place cluster its middle frame falls in."""
    cache = d / "scenes.json"
    if cache.exists():
        return json.loads(cache.read_text())["episode_scene"]
    import torch  # pyright: ignore[reportMissingImports]
    from scipy.cluster.hierarchy import fcluster, linkage

    from automat.surprise.minicpm import MiniCPMo, video_frames

    video = next(p for p in d.glob("clip.*") if p.suffix != ".wav")
    mids = [(grid[a] + grid[b - 1]) / 2 for a, b in eps]
    frames = video_frames(video, mids)
    m = MiniCPMo(mode="omni")
    m._load()  # pyright: ignore[reportPrivateUsage]
    model, tok = m._model, m._tokenizer  # pyright: ignore[reportPrivateUsage]
    proc = m._duplex().processor  # pyright: ignore[reportPrivateUsage]
    emb = []
    with torch.inference_mode():
        for f in frames:
            h = model.get_vision_embedding(proc.process_image([f], max_slice_nums=1).to("cuda"))[0]
            emb.append(torch.nn.functional.normalize(h.float().mean(dim=-2).reshape(-1), dim=0))
    e = torch.stack(emb).cpu().numpy()
    labels = fcluster(linkage(e, "average", metric="cosine"), CLUSTER_DISTANCE, "distance")
    captions: dict[int, str] = {}
    for c in sorted(set(labels)):
        idx = np.where(labels == c)[0]
        centre = idx[np.argmax(e[idx] @ e[idx].mean(axis=0))]
        with torch.inference_mode():
            ans = model.chat(
                msgs=[{"role": "user", "content": [frames[centre], CAPTION]}],
                tokenizer=tok,
                max_new_tokens=16,
                do_sample=False,
                max_slice_nums=1,
            )
        captions[int(c)] = str(ans).strip().rstrip(".").lower()
    out = [captions[int(c)] for c in labels]
    cache.write_text(
        json.dumps(
            {
                "episode_scene": out,
                "episode_cluster": [int(c) for c in labels],
                "captions": captions,
                "episode_time": [float(t) for t in mids],
            },
            indent=1,
        )
    )
    m.close()
    del model, proc, m, emb
    free_gpu()
    return out


def prepare(d: Path):
    z = np.load(d / "curves.npz")
    grid = z["t"]
    raw = json.loads((d / "words.json").read_text())
    words = [Word(w["text"], w["start"], w["end"]) for w in raw]
    bits = np.array([w["bits"] for w in raw])
    eps = episodes(cuts(np.nan_to_num(z["omni_speak"])), 0, len(grid))
    scene_of_ep = scenes(d, grid, eps)
    ep_end = np.array([grid[b - 1] for _, b in eps])
    lines = lines_of(words)
    lower = {w.text.strip(".,?!;:'\"").lower() for w in words if w.text[:1].islower()}
    known = {n for ln in lines for n in ln.names if n.lower() not in lower}  # never lowercase
    lines = [replace(ln, names=tuple(n for n in ln.names if n in known)) for ln in lines]
    lines = retag(lines, known)
    n_sessions = int(np.ceil(grid[-1] / SESSION))
    session_of_line = [min(int(ln.start // SESSION), n_sessions - 1) for ln in lines]
    scene_of_line = [
        scene_of_ep[min(int(np.searchsorted(ep_end, ln.start)), len(eps) - 1)] for ln in lines
    ]
    rng = np.random.default_rng(0)
    ep_items: list[list[Item]] = [[] for _ in range(n_sessions)]
    for (a, b), sc in zip(eps, scene_of_ep, strict=True):
        idx = words_in(words, grid, (a, b))
        if not idx:
            continue
        s = min(int(words[idx[0]].start // SESSION), n_sessions - 1)
        ep_items[s].append(
            Item(
                s,
                words[idx[0]].start,
                words[idx[-1]].end,
                " ".join(words[i].text for i in idx),
                (),
                sc,
                float(np.mean(bits[idx])),
                rand=float(rng.random()),
            )
        )
    sess_words = [
        [w.text for w in words if min(int(w.start // SESSION), n_sessions - 1) == s]
        for s in range(n_sessions)
    ]
    return lines, session_of_line, scene_of_line, ep_items, sess_words, n_sessions


reader: Reader | None = None
all_rows = []
for arg in sys.argv[1:]:
    d = Path(arg).expanduser()
    lines, session_of_line, scene_of_line, ep_items, sess_words, n_sessions = prepare(d)
    if reader is None:
        reader = Reader()
    rows, finals = [], {}
    for budget in BUDGETS:
        for policy in POLICIES:
            store = Store(policy, budget)
            seen: list[str] = []
            for s in range(n_sessions):
                if s > 0:
                    b_w = sess_words[s][:B_WORDS]
                    b_text = " ".join(b_w)
                    carried = carried_mask(seen, b_w)
                    mem = render(store)

                    def score(m: str, _r: Reader = reader, _b: str = b_text) -> np.ndarray:
                        return _r.word_bits(NOTE_PREFIX + (m or "(none)") + STORY_PREFIX, _b)

                    bits = score(mem)
                    ok = np.isfinite(bits) & carried
                    rows.append(
                        {
                            "film": d.name,
                            "budget": budget,
                            "policy": policy,
                            "session": s,
                            "store_words": store.n_words,
                            "bits_carried": float(bits[ok].mean()),
                            "n_carried": int(ok.sum()),
                        }
                    )
                    if policy == "entity+payoff":  # what each name's lines were worth here
                        payoff = {}
                        for n in {it.key for it in store.items}:
                            rest = Store(policy, budget, [it for it in store.items if it.key != n])
                            payoff[n] = float((score(render(rest))[ok] - bits[ok]).sum())
                        store.payoff = payoff
                seen += sess_words[s]
                idx = [i for i, x in enumerate(session_of_line) if x <= s]
                names = recurring_names([lines[i] for i in idx], [session_of_line[i] for i in idx])
                mine = [i for i, x in enumerate(session_of_line) if x == s]
                mentions = mention_items(
                    [lines[i] for i in mine], s, [scene_of_line[i] for i in mine]
                )
                store = rebuild(store, ep_items[s], mentions, seen, names)
            finals[f"{policy}|{budget}"] = {
                "text": render(store),
                "items": [asdict(it) for it in store.items],
                "payoff": store.payoff,
            }
            print(d.name, budget, policy, "done", flush=True)
    (d / "store.json").write_text(json.dumps({"scores": rows, "final": finals}, indent=1))
    all_rows += rows

# bits saved per carried word against no store, over films x sessions
base = {
    (r["film"], r["budget"], r["session"]): r["bits_carried"]
    for r in all_rows
    if r["policy"] == "none"
}
boot = np.random.default_rng(0)
for budget in BUDGETS:
    print(f"\nbudget {budget} words: bits saved per carried word (95% CI over film x session)")
    for policy in POLICIES[1:]:
        g = np.array(
            [
                base[(r["film"], budget, r["session"])] - r["bits_carried"]
                for r in all_rows
                if r["policy"] == policy and r["budget"] == budget
            ]
        )
        bs = [boot.choice(g, len(g)).mean() for _ in range(2000)]
        print(
            f"  {policy:14s} {g.mean():5.2f} [{np.percentile(bs, 2.5):.2f},"
            f" {np.percentile(bs, 97.5):.2f}]  n={len(g)}"
        )
