"""Films cut into sessions and episodes, with each episode available as words, audio or a frame:
the material for the keep policy (scripts/keep_values.py, scripts/keep_policy.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from automat.bench.carryover import _STOP, norm
from automat.bench.film import Word, cuts, episodes, words_in, zscore
from automat.bench.store import name_of
from automat.surprise.audio import load_mono
from automat.surprise.minicpm import video_frames

SESSION, B_WORDS, AGES, N_NULL = 600, 800, (1, 2), 4
SR = 16000
HEAD, TAIL = "Notes from an earlier session:", "\nThe story continues:"
SENSES = ("words", "audio", "frame")


class Film:
    def __init__(self, d: Path, frames: bool = True) -> None:
        self.d = d
        z = np.load(d / "curves.npz")
        self.grid = z["t"]
        self.omni = np.nan_to_num(z["omni_speak"])
        self.embed = np.nan_to_num(z["embed"]) if "embed" in z else np.zeros(len(self.grid))
        self.loud = np.nan_to_num(z["loud"]) if "loud" in z else np.zeros(len(self.grid))
        raw = json.loads((d / "words.json").read_text())
        self.words = [Word(w["text"], w["start"], w["end"]) for w in raw]
        self.bits = np.array([w["bits"] for w in raw])
        self.audio, _ = load_mono(d / "clip.wav", SR)
        self.audio = self.audio.astype(np.float32)
        self.n_sessions = int(np.ceil(self.grid[-1] / SESSION))
        self.eps = episodes(cuts(self.omni), 0, len(self.grid))
        self.frames: list[Any] = []
        if frames:
            video = next(p for p in d.glob("clip.*") if p.suffix != ".wav")
            self.frames = video_frames(
                video, [(self.grid[a] + self.grid[b - 1]) / 2 for a, b in self.eps]
            )
        self.ep_words = [words_in(self.words, self.grid, e) for e in self.eps]
        self.session_of_ep = [
            min(int(self.t0(e) // SESSION), self.n_sessions - 1) for e in self.eps
        ]

    def t0(self, e: tuple[int, int]) -> float:
        return float(self.grid[e[0] - 1]) if e[0] > 0 else 0.0

    def t1(self, e: tuple[int, int]) -> float:
        return float(self.grid[e[1] - 1])

    def session_words(self, s: int) -> list[str]:
        return [
            w.text for w in self.words if min(int(w.start // SESSION), self.n_sessions - 1) == s
        ]

    def item(self, i: int, sense: str) -> Any:
        e = self.eps[i]
        if sense == "words":
            return " ".join(self.words[j].text for j in self.ep_words[i]) or None
        if sense == "audio":
            return self.audio[int(self.t0(e) * SR) : int(self.t1(e) * SR)]
        return self.frames[i]

    def affect(self, i: int) -> dict[str, float]:
        """Arousal and valence of episode i, read from surprise alone (Joffily & Coricelli 2013):
        arousal is how large the surprise is (mean z of omni speak, picture change and loudness);
        valence is which way it is heading, minus its slope within the episode (per minute) and
        minus its change from the episode before."""
        if not hasattr(self, "_arousal"):
            self._arousal = (zscore(self.omni) + zscore(self.embed) + zscore(self.loud)) / 3
        a, b = self.eps[i]
        cur = self._arousal[a:b]
        mean = float(cur.mean())
        slope = float(np.polyfit(np.arange(len(cur)), cur, 1)[0]) * 60 if len(cur) > 2 else 0.0
        prev = float(self._arousal[slice(*self.eps[i - 1])].mean()) if i > 0 else mean
        return {"arousal": mean, "valence": -slope, "valence_prev": prev - mean}

    def features(
        self, i: int, s: int, seen_counts: dict[str, int], names: set[str]
    ) -> dict[str, float]:
        """What a keep rule may know about episode i when session s is about to start."""
        a, b = self.eps[i]
        idx = self.ep_words[i]
        toks = [norm(self.words[j].text) for j in idx]
        content = [w for w in toks if len(w) >= 4 and w not in _STOP]
        dur = self.t1(self.eps[i]) - self.t0(self.eps[i])
        speech = len({int(self.words[j].start) for j in idx}) / max(dur, 1.0)
        return {
            "age": s - self.session_of_ep[i],
            "seconds": dur,
            "n_words": len(idx),
            "speech": min(speech, 1.0),
            "names": sum(1 for j in idx if name_of(self.words[j].text) in names),
            "recurring": sum(1 for w in set(content) if seen_counts.get(w, 0) >= 3),
            "text_bits": float(np.mean(self.bits[idx])) if idx else 0.0,
            "omni": float(self.omni[a:b].mean()),
            "embed": float(self.embed[a:b].mean()),
            "loud": float(self.loud[a:b].mean()),
        }


Where = dict[int, tuple[int, int]]  # film word -> (session, index within the session)


Sink = tuple[Any, list[int]]  # (cache, token indices): what every kept state starts with


def states(reader: Any, f: Film, upto: int | None = None) -> tuple[list[Any], Where, Sink]:
    """Per session: (cache on CPU, token range of each of its words, first position), for every
    film word its (session, index within the session), and the sink.

    The sink is HEAD read first, at position 0. A slice of cache taken from mid-session has no
    first token for attention to rest on (the attention sink of StreamingLLM), and without one
    a kept slice cost ~500 bits per session instead of saving any; so every kept state is the
    sink followed by the chosen slices."""
    out: list[Any] = []
    where: Where = {}
    kv0, _, pos = reader.session_state(HEAD, 0)
    sink: Sink = (kv0, list(range(pos)))
    for s in range(f.n_sessions if upto is None else min(upto, f.n_sessions)):
        idx = [
            i for i, w in enumerate(f.words) if min(int(w.start // SESSION), f.n_sessions - 1) == s
        ]
        for k, i in enumerate(idx):
            where[i] = (s, k)
        text = " ".join(f.words[i].text for i in idx)
        if not text:
            out.append((None, [], pos))
            continue
        kv, word_tok, n = reader.session_state(text, pos)
        out.append((kv, word_tok, pos))
        pos += n
    return out, where, sink


def token_idx(st: list[Any], where: Where, f: Film, ep: int) -> tuple[int, list[int]]:
    """The session an episode was heard in and its words' token indices in that session's cache."""
    ws = f.ep_words[ep]
    s = where[ws[0]][0]
    word_tok = st[s][1]
    idx = [t for i in ws if i in where and where[i][0] == s for t in range(*word_tok[where[i][1]])]
    return s, idx
