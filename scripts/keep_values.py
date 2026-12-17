"""What is each episode worth to keep, as words, as audio or as a frame? (Keep policy, part 1.)

    uv run python scripts/keep_values.py CURVES_DIR [CURVES_DIR ...]

Each CURVES_DIR is an output of scripts/film_surprise.py. The film is cut into SESSION-second
sessions and into episodes (EM-LLM cuts on MiniCPM-o's omni curve). For each session k >= 1, every
episode from the two sessions before it is tried alone as memory, once per sense:

- `words`: its subtitle words;
- `audio`: its sound (MiniCPM-o's audio encoder, about 13 tokens a second);
- `frame`: its middle frame (64 tokens).

MiniCPM-o's language model then reads session k's dialogue (first B_WORDS words) after that one
item, and the item's worth is the bits it saves on session k's carried words (content words heard
in an earlier session, not in the last 100 words), summed, against an empty memory.

The noise floor: the same test with items taken from a different film (same senses, similar
size), which can only help by chance or by telling the model "this is an old film". A kept item
has to beat that.

Writes CURVES_DIR/keep_values.json: one row per (session, item, sense) with its worth, its token
cost and the features a keep rule may use (none of which look at the future).
"""

import json
import sys
from pathlib import Path

import numpy as np

from automat.bench.carryover import carried_mask, norm
from automat.bench.keep import AGES, B_WORDS, HEAD, N_NULL, SENSES, SESSION, SR, TAIL, Film
from automat.bench.omni_memory import OmniReader
from automat.bench.store import lines_of

films = [Film(Path(a).expanduser()) for a in sys.argv[1:]]
reader = OmniReader()
for fi, f in enumerate(films):
    other = films[(fi + 1) % len(films)] if len(films) > 1 else None
    rng = np.random.default_rng(fi)
    lines = lines_of(f.words)
    rows = []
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
        base, base_tok = reader.word_bits([HEAD, TAIL], b_text)
        ok = carried & np.isfinite(base)

        def worth(part, _b=b_text, _base=base, _bt=base_tok, _ok=ok):
            bits, tok = reader.word_bits([HEAD, part, TAIL], _b)
            return float((_base[_ok] - bits[_ok]).sum()), tok - _bt

        for i in [i for i, x in enumerate(f.session_of_ep) if s - x in AGES]:
            feats = f.features(i, s, counts, names)
            for sense in SENSES:
                part = f.item(i, sense)
                if part is None or (sense == "audio" and len(part) < SR):
                    continue
                gain, tok = worth(part)
                rows.append({"session": s, "ep": i, "sense": sense, "gain": gain, "tokens": tok,
                             "n_carried": int(ok.sum()), "null": False, **feats})  # fmt: skip
        if other is not None:  # the noise floor: items from another film
            for j in rng.choice(len(other.eps), N_NULL, replace=False):
                for sense in SENSES:
                    part = other.item(int(j), sense)
                    if part is None or (sense == "audio" and len(part) < SR):
                        continue
                    gain, tok = worth(part)
                    null = {"session": s, "ep": int(j), "sense": sense, "gain": gain}
                    rows.append(null | {"tokens": tok, "n_carried": int(ok.sum()), "null": True})
        print(f"{f.d.name} session {s}: {len(rows)} rows", flush=True)
    (f.d / "keep_values.json").write_text(json.dumps(rows))
