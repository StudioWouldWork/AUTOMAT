# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""The loop: predict, measure surprise, cut episodes, store, retrieve, predict better.

run_session streams one session (an episode of a podcast, a stand-up set, a show night) as it would run live.
evaluate is the overnight score: does retrieved memory lower surprise on the next, held-out session?
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from automat.memory.memory import Config, MemoryStore, Segmenter
from automat.memory.retrieve import Weights, retrieve
from automat.memory.surprise import Cache, ContentModel, LaughModel, SlotStats, shows_surprise
from automat.memory.textutil import ngrams, tokens
from automat.memory.types import ROOM, Episode, Utterance

CACHE_MODES = ("none", "random", "gist", "full")


@dataclass
class State:
    """Everything that persists between sessions."""

    store: MemoryStore
    model: ContentModel = field(default_factory=ContentModel)
    laughs: LaughModel = field(default_factory=LaughModel)
    stats: SlotStats = field(default_factory=SlotStats)


@dataclass
class SessionResult:
    session: str
    episodes: list[Episode]
    bits_per_token: float
    retrieved: list[
        list[str]
    ]  # episode ids in working memory, at the start and after each boundary
    callback_bits_per_token: float = float(
        "nan"
    )  # on lines that repeat a phrase from an earlier session


def _cache(eps: list[Episode], mode: str, tonight: list[str]) -> Cache:
    """Working memory: tonight so far (every mode) plus the retrieved episodes (the part being tested)."""
    texts = list(tonight)
    if mode == "gist":
        texts += [e.gist + "\n" + "\n".join(e.details) for e in eps]
    elif mode in ("full", "random"):
        texts += [e.text for e in eps]
    return Cache(texts)


def run_session(
    utts: list[Utterance],
    st: State,
    k: int = 3,
    cache_mode: str = "full",
    named: set[str] | None = None,
    learn: bool = True,
    weights: Weights | None = None,
    seed: int = 0,
    callback_grams: set[str] | None = None,
) -> SessionResult:
    cfg = st.store.cfg
    seg = Segmenter(cfg)
    session = utts[0].session
    present = {u.speaker for u in utts}  # live: tonight's checked-in roster from the web app
    known = set(st.store.sheets) | present
    rand = cache_mode == "random"

    def fetch(cue: str = "", shape=None) -> list[Episode]:
        if cache_mode == "none":
            return []
        return retrieve(
            st.store,
            present,
            cue,
            shape,
            k=k,
            w=weights,
            seed=seed + len(st.store.episodes),
            random_only=rand,
        )

    log = st.store.log
    wm = fetch()
    if wm:
        log.emit(
            "MemoryRetrieved",
            {"session": session, "cue": "start", "episodes": [e.id for e in wm]},
            t=utts[0].t,
        )
    tonight: list[str] = []
    cache = _cache(wm, cache_mode, tonight)
    base = Cache()  # tonight only: the counterfactual without retrieved memory
    acc_bits, acc_toks = 0.0, 0

    def settle(eps: list[Episode]) -> None:
        """Credit the episodes that were in working memory with the surprise they saved, shared equally."""
        nonlocal acc_bits, acc_toks
        if eps and acc_toks:
            for e in eps:
                e.retrieved += 1
                e.credit += acc_bits / acc_toks / len(eps)
        acc_bits, acc_toks = 0.0, 0

    retrieved_log = [[e.id for e in wm]]

    cur: list[Utterance] = []
    cur_reason = "session"
    episodes: list[Episode] = []
    sbar = None
    total_bits, total_toks = 0.0, 0
    cb_bits, cb_toks = 0.0, 0

    for i, u in enumerate(utts):
        bits = st.model.surprisal(u.text, cache)
        if wm and bits:
            acc_bits += sum(st.model.surprisal(u.text, base)) - sum(bits)
            acc_toks += len(bits)
        total_bits += sum(bits)
        total_toks += len(bits)
        if callback_grams and ngrams(tokens(u.text)) & callback_grams:
            cb_bits += sum(bits)
            cb_toks += len(bits)
        u.surprisal = float(np.mean(bits)) if bits else 0.0
        u.z = st.stats.z(u.speaker, u.surprisal)
        if sbar is None:
            u.tension = u.resolution = 0.0
            sbar = u.surprisal
        else:
            u.tension = max(0.0, u.surprisal - sbar)
            u.resolution = max(0.0, sbar - u.surprisal)
            sbar = 0.7 * sbar + 0.3 * u.surprisal
        u.room_surprisal = st.laughs.observe(u.laugh)
        u.room_z = st.stats.z(ROOM, u.room_surprisal)
        if u.laugh:
            u.resolution += 1.0  # a laugh is the room's resolution, observed
        if i > 0 and u.speaker != utts[i - 1].speaker and shows_surprise(u.text):
            utts[i - 1].reacted_by.append(u.speaker)

        hooks_here = [
            h for h, hk in st.store.hooks.items() if hk.is_slot and h in " ".join(tokens(u.text))
        ]
        if hooks_here:
            log.emit(
                "CallbackDetected",
                {"session": session, "speaker": u.speaker, "hooks": hooks_here},
                t=u.t,
            )

        reason = seg.boundary(cur, u)
        if reason and reason.startswith("surprise:"):
            slot = reason.split(":", 1)[1]
            log.emit(
                "SurprisePeak",
                {
                    "session": session,
                    "slot": slot,
                    "z": round(u.room_z if slot == ROOM else u.z, 3),
                },
                t=u.t,
            )
        if reason and cur:
            ep = st.store.close_episode(cur, cur_reason, known)
            episodes.append(ep)
            cur, cur_reason = [], reason
            settle(wm)
            wm = fetch(ep.text, ep.shape)  # re-cue working memory from what just happened
            cache = _cache(wm, cache_mode, tonight)
            retrieved_log.append([e.id for e in wm])
            if wm:
                log.emit(
                    "MemoryRetrieved",
                    {"session": session, "cue": ep.id, "episodes": [e.id for e in wm]},
                    t=u.t,
                )
        elif reason:
            cur_reason = reason
        cur.append(u)
        seg.after(u)
        tonight.append(u.text)
        cache.add(u.text)
        base.add(u.text)

    settle(wm)
    if cur:
        episodes.append(st.store.close_episode(cur, cur_reason, known))
    if learn:
        st.model.update(
            "\n".join(u.text for u in utts)
        )  # overnight consolidation into the slow model
    st.store.end_night(named)
    return SessionResult(
        session,
        episodes,
        total_bits / max(1, total_toks),
        retrieved_log,
        cb_bits / cb_toks if cb_toks else float("nan"),
    )


def build(
    sessions: list[list[Utterance]], cfg: Config | None = None, **kw
) -> tuple[State, list[SessionResult]]:
    st = State(store=MemoryStore(cfg))
    results = [run_session(copy.deepcopy(s), st, **kw) for s in sessions]
    return st, results


def evaluate(sessions: list[list[Utterance]], cfg: Config | None = None, k: int = 3) -> list[dict]:
    """For each session after the first: build state from the sessions before it, then score this one with no
    memory, random memory, gist-plus-details memory and full-episode memory. Lower bits/token = less surprise."""
    rows = []
    for n in range(1, len(sessions)):
        base, _ = build(sessions[:n], cfg, k=k)
        earlier = set().union(*(ngrams(tokens(u.text)) for s in sessions[:n] for u in s))
        row: dict[str, str | float] = {"session": sessions[n][0].session}
        for mode in CACHE_MODES:
            st = copy.deepcopy(base)
            res = run_session(
                copy.deepcopy(sessions[n]),
                st,
                k=k,
                cache_mode=mode,
                learn=False,
                callback_grams=earlier,
            )
            row[mode] = round(res.bits_per_token, 4)
            row[f"cb_{mode}"] = round(res.callback_bits_per_token, 4)
        rows.append(row)
    return rows


def laugh_baseline(sessions: list[list[Utterance]]) -> dict:
    """Laugh-history baseline against a constant base rate: log-loss in bits, and AUROC when both classes occur."""
    lm = LaughModel()
    ys, ps = [], []
    for s in sessions:
        for u in s:
            ps.append(lm.p())
            ys.append(int(u.laugh))
            lm.observe(u.laugh)
    if not ys:
        return {}
    base = sum(ys) / len(ys)
    ll = lambda p, y: -math.log2(p if y else 1 - p)
    out = {
        "utterances": len(ys),
        "laugh_rate": round(base, 3),
        "logloss_history": round(float(np.mean([ll(p, y) for p, y in zip(ps, ys)])), 4),
        "logloss_constant": round(
            float(np.mean([ll(min(max(base, 1e-3), 1 - 1e-3), y) for y in ys])), 4
        ),
    }
    if 0 < sum(ys) < len(ys):
        from sklearn.metrics import roc_auc_score

        out["auroc_history"] = round(float(roc_auc_score(ys, ps)), 3)
    return out
