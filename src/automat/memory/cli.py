# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Command line.

  automat memory run DATA --out STORE_DIR      stream every session, write the readable store
  automat memory evaluate DATA                 overnight score: does memory lower surprise?
  automat memory retrieve STORE_DIR --present DANA RAY --cue "the frill thing"
  automat memory forget STORE_DIR NAME         "forget me"

DATA is a folder of transcripts (*.txt, utterance *.jsonl) or a corpus file in the common format
(automat.data, one Session per line), whose sessions run in file order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from automat.memory.ingest import from_session, read_sessions
from automat.memory.memory import MemoryStore
from automat.memory.pipeline import build, evaluate, laugh_baseline
from automat.memory.retrieve import retrieve


def _print_run(results, store) -> None:
    for r in results:
        print(f"\n== {r.session}: {len(r.episodes)} episodes, {r.bits_per_token:.2f} bits/token")
        for e in r.episodes:
            flag = "resolved" if e.resolved else f"debt {e.surprise_debt:+.2f}"
            hooks = f"  hooks: {', '.join(e.hooks)}" if e.hooks else ""
            ops = ", ".join(f"{w['slot']}:{w['op']}" for w in e.writes if w["op"] != "NOOP")
            print(
                f"  {e.id}  [{e.boundary_reason}]  laughs={e.laughs}  {flag}  shape={e.shape}{hooks}"
            )
            print(f"     gist: {e.gist[:110]}")
            if ops:
                print(f"     writes: {ops}")
    print("\n== hooks promoted to shared-object slots")
    for g, h in store.hooks.items():
        if h.is_slot:
            print(f"  '{g}': {len(h.episodes)} uses, wear {h.wear:.2f}")
    ranked = sorted((e for e in store.episodes if e.retrieved), key=lambda e: -e.usefulness)
    if ranked:
        print("\n== most useful when retrieved (bits/token saved per retrieval)")
        for e in ranked[:5]:
            print(f"  {e.id}  {e.usefulness:+.3f} over {e.retrieved} retrievals   {e.gist[:70]}")
        fading = store.fading()
        print(f"  fading (retrieved 3+ times, saved nothing): {[e.id for e in fading] or 'none'}")
    print("\n== sheets")
    for s in store.sheets.values():
        if s.kind != "hook":
            print(
                f"  {s.name:8s} kind={s.kind:6s} updates={s.updates} present_for={len(s.present_for)} "
                f"knows_episodes={len(s.knows_episodes)} knows_hooks={s.knows_hooks}"
            )


def load(data: str):
    """A folder of transcripts, or a corpus file in the common format."""
    path = Path(data)
    if path.is_file():
        from automat.data import read_sessions as read_corpus

        return [s for s in (from_session(x) for x in read_corpus(path)) if s]
    return read_sessions(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="automat memory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("data")
    p.add_argument("--out", default="memory_store")
    p.add_argument("-k", type=int, default=3)
    p.add_argument(
        "--named",
        nargs="*",
        default=None,
        help="live mode: only these people persist; everyone else ends with the night. "
        "Leave out for published recordings (podcasts, stand-up specials), where every speaker persists.",
    )
    p = sub.add_parser("evaluate")
    p.add_argument("data")
    p.add_argument("-k", type=int, default=3)
    p = sub.add_parser("retrieve")
    p.add_argument("store")
    p.add_argument("--present", nargs="*", default=[])
    p.add_argument("--cue", default="")
    p.add_argument("-k", type=int, default=3)
    p = sub.add_parser("forget")
    p.add_argument("store")
    p.add_argument("name")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        sessions = load(a.data)
        named = {n.upper() for n in a.named} if a.named is not None else None
        st, results = build(sessions, k=a.k, named=named)
        _print_run(results, st.store)
        st.store.save(a.out)
        import pathlib

        with open(pathlib.Path(a.out) / "events.jsonl", "w") as f:
            for ev in st.store.log.events:
                f.write(json.dumps(ev) + "\n")
        counts = {}
        for ev in st.store.log.events:
            counts[ev["type"]] = counts.get(ev["type"], 0) + 1
        print(f"events: {counts}")
        print(f"\nwrote readable store to {a.out}/")
    elif a.cmd == "evaluate":
        sessions = load(a.data)
        rows = evaluate(sessions, k=a.k)
        print("bits/token on each held-out session (lower = memory made it less surprising)")
        print(f"{'':12s} {'all lines':^35s}   {'callback lines':^35s}")
        print(
            f"{'session':12s}" + "".join(f"{m:>9s}" for m in ("none", "random", "gist", "full")) * 2
        )
        for r in rows:
            print(
                f"{r['session']:12s}"
                + "".join(f"{r[m]:9.3f}" for m in ("none", "random", "gist", "full"))
                + "".join(f"{r['cb_' + m]:9.3f}" for m in ("none", "random", "gist", "full"))
            )
        print("\nlaugh-history baseline:", json.dumps(laugh_baseline(sessions)))
    elif a.cmd == "retrieve":
        store = MemoryStore.load(a.store)
        for e in retrieve(store, {p.upper() for p in a.present}, a.cue, k=a.k):
            print(
                f"{e.id}  people={e.main + e.supporting}  hooks={e.hooks}\n   gist: {e.gist}\n   details: {e.details}"
            )
    elif a.cmd == "forget":
        store = MemoryStore.load(a.store)
        n = store.forget(a.name)
        store.save(a.store)
        print(f"forgot {a.name.upper()}: sheet deleted, {n} episodes removed, mentions scrubbed")


if __name__ == "__main__":
    main()
