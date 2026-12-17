"""The fourth sense: an episode kept as the model's own cached state. (Keep policy, part 1b.)

    uv run python scripts/keep_state.py CURVES_DIR [CURVES_DIR ...]

Run after scripts/keep_values.py. Each session's subtitles are read once by MiniCPM-o's language
model, at positions that run on through the film, and the cache is kept. An episode's `state`
item is the slice of that cache for its words, at the positions they were read at: what the model
built while hearing them in context, not the words read again. Its worth is measured exactly like
the other senses (same sessions, same carried words, same floor test with another film's items)
and the rows are added to CURVES_DIR/keep_values.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

from automat.bench.carryover import carried_mask, norm
from automat.bench.keep import AGES, B_WORDS, HEAD, N_NULL, SESSION, TAIL, Film, states, token_idx
from automat.bench.omni_memory import OmniReader, state_slices
from automat.bench.store import lines_of
from automat.surprise.text_lm import free_gpu

films = [Film(Path(a).expanduser(), frames=False) for a in sys.argv[1:]]
reader = OmniReader()


# Null items come from the first two sessions of the next film, so only those stay in memory.
null_states = {f.d.name: states(reader, f, upto=2) for f in films} if len(films) > 1 else {}
for fi, f in enumerate(films):
    other = films[(fi + 1) % len(films)] if len(films) > 1 else None
    st, where, sink = states(reader, f)
    print(f.d.name, "states read", flush=True)
    rng = np.random.default_rng(100 + fi)
    lines = lines_of(f.words)
    path = f.d / "keep_values.json"
    rows = [r for r in json.loads(path.read_text()) if r["sense"] != "state"]
    for s in range(1, f.n_sessions):
        b_w = f.session_words(s)[:B_WORDS]
        if len(b_w) < 50:
            continue
        b_text = " ".join(b_w)
        seen = [w.text for w in f.words if w.start < s * SESSION]
        carried = carried_mask(seen, b_w)
        counts: dict[str, int] = {}
        for w in seen:
            counts[norm(w)] = counts.get(norm(w), 0) + 1
        names = {n for ln in lines if ln.start < s * SESSION for n in ln.names}
        next_pos = st[s][2]
        base, base_tok = reader.word_bits([HEAD, TAIL], b_text)
        ok = carried & np.isfinite(base)

        def worth(kv, idx, _b=b_text, _base=base, _bt=base_tok, _ok=ok, _np=next_pos, _sk=sink):
            cache = state_slices([_sk, (kv, idx)])
            n_kept = len(_sk[1]) + len(idx)
            bits, tok = reader.word_bits([HEAD, TAIL], _b, past=(cache, n_kept, _np))
            return float((_base[_ok] - bits[_ok]).sum()), tok - _bt

        for i in [i for i, x in enumerate(f.session_of_ep) if s - x in AGES and f.ep_words[i]]:
            si, idx = token_idx(st, where, f, i)
            if not idx:
                continue
            gain, tok = worth(st[si][0], idx)
            feats = f.features(i, s, counts, names)
            rows.append({"session": s, "ep": i, "sense": "state", "gain": gain, "tokens": tok,
                         "n_carried": int(ok.sum()), "null": False, **feats})  # fmt: skip
        if other is not None:
            ost, owhere, _ = null_states[other.d.name]
            cands = [
                j
                for j in range(len(other.eps))
                if other.ep_words[j] and all(w in owhere for w in other.ep_words[j])
            ]
            for j in rng.choice(cands, min(N_NULL, len(cands)), replace=False):
                si, idx = token_idx(ost, owhere, other, int(j))
                if idx:
                    gain, tok = worth(ost[si][0], idx)
                    null = {"session": s, "ep": int(j), "sense": "state", "gain": gain}
                    rows.append(null | {"tokens": tok, "n_carried": int(ok.sum()), "null": True})
        print(f"{f.d.name} session {s} state rows done", flush=True)
    path.write_text(json.dumps(rows))
    del st, where
    free_gpu()
