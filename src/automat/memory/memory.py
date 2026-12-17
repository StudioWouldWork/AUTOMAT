# Ported from automat-memory (2026-12-05); see automat/memory/__init__.py.
"""Segmentation, encoding, sheets, hooks and the readable store.

Boundaries: hard ones (session start, long gap, topic change: CAST's time / place / topic, with Show Control
supplying the rest live) plus surprise ones inside them (EM-LLM), per slot, relative to what was expected.

Encoding (Spens & Burgess): an extractive gist plus the least predictable lines, the valence shape, the surprise
profile and the participants with their roles (CAST main / supporting characters).

Writes (Theory, Memory as attractors): per slot, AUTOMAT's surprise about the slot against the slot's own
estimated surprise picks the write. 'who' is corrected by AUTOMAT's surprise; 'knows' by the slot's resolving.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from automat.memory.events import EventLog
from automat.memory.surprise import shows_surprise
from automat.memory.textutil import cosine, embed, ngrams, resample, tokens
from automat.memory.types import ROOM, SELF, Episode, Hook, Sheet, Utterance


@dataclass
class Config:
    gap_s: float = 60.0  # hard boundary after a silence this long
    topic_cos: float = (
        0.04  # hard boundary when a line shares almost nothing with the episode so far
    )
    surprise_z: float = 2.0  # surprise boundary: this many SDs above the slot's expected surprise
    min_len: int = 4  # no topic or surprise boundary inside the first lines of an episode
    write_z: float = 1.5  # threshold for "AUTOMAT was surprised by this slot" in the four-square
    hook_min: int = 3  # recurrences before a phrase becomes a shared-object slot
    n_details: int = 3


class Segmenter:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pending_room = False

    def boundary(self, cur: list[Utterance], u: Utterance) -> str | None:
        """Reason a new episode starts at u, or None. Call before u is appended to cur."""
        if not cur:
            return "session"
        if self.pending_room:
            self.pending_room = False
            return "surprise:ROOM"
        if u.t - cur[-1].t > self.cfg.gap_s:
            return "gap"
        if len(cur) >= self.cfg.min_len:
            if u.z > self.cfg.surprise_z:
                return f"surprise:{u.speaker}"
            vec = embed([u.text])[0]
            centroid = embed([" ".join(x.text for x in cur)])[0]
            if cosine(vec, centroid) < self.cfg.topic_cos and len(tokens(u.text)) >= 6:
                return "topic"
        return None

    def after(self, u: Utterance) -> None:
        """An unexpected laugh closes the episode after the line it follows."""
        if u.laugh and u.room_z > self.cfg.surprise_z:
            self.pending_room = True


class MemoryStore:
    def __init__(self, cfg: Config | None = None, log: EventLog | None = None):
        self.cfg = cfg or Config()
        self.log = log or EventLog()
        self.sheets: dict[str, Sheet] = {}
        self.episodes: list[Episode] = []
        self.hooks: dict[str, Hook] = {}
        self._gram_occ: dict[str, dict[tuple, bool]] = defaultdict(
            dict
        )  # n-gram -> {(episode, line): landed}
        self._gram_hook: dict[str, str] = {}  # n-gram -> hook phrase it belongs to
        self._hook_occ: dict[str, dict[tuple, bool]] = {}  # hook phrase -> its line occurrences

    # ---------- encoding ----------
    def close_episode(self, utts: list[Utterance], reason: str, known_names: set[str]) -> Episode:
        cfg = self.cfg
        idx = len(self.episodes)
        session = utts[0].session
        ep_id = f"{session}#{idx:04d}"
        texts = [u.text for u in utts]
        full = "\n".join(f"{u.speaker}: {u.text}" for u in utts)
        vecs = embed(texts)
        centroid = vecs.mean(axis=0)
        central = np.argsort([-cosine(v, centroid) for v in vecs])[:2]
        gist = " / ".join(f"{utts[i].speaker}: {utts[i].text}" for i in sorted(central))
        surprising = np.argsort([-u.surprisal for u in utts])[: cfg.n_details]
        details = [f"{utts[i].speaker}: {utts[i].text}" for i in sorted(surprising)]

        main = sorted({u.speaker for u in utts})
        body = " ".join(u.text for u in utts)
        supporting = sorted(
            n
            for n in known_names
            if n not in main
            and n != ROOM
            and not n.startswith("HOOK:")
            and re.search(rf"\b{re.escape(n)}\b", body, re.I)
        )

        # valence shape: cumulative resolution minus tension (down = trouble, up = it lands)
        curve, acc = [], 0.0
        for u in utts:
            acc += u.resolution - u.tension
            curve.append(acc)
        curve = [c - curve[0] for c in curve]
        scale = max(1e-6, max(abs(c) for c in curve))
        shape = [round(v / scale, 3) for v in resample(curve, 8)]

        profile: dict[str, float] = {}
        for u in utts:
            profile[u.speaker] = round(max(profile.get(u.speaker, -9.0), u.z), 3)
        profile[ROOM] = round(max(u.room_z for u in utts), 3)
        laughs = sum(u.laugh for u in utts)
        tension = sum(u.tension for u in utts)
        resolution = sum(u.resolution for u in utts)
        debt = round(tension - resolution, 3)

        ep = Episode(
            id=ep_id,
            session=session,
            t_start=utts[0].t,
            t_end=utts[-1].t,
            boundary_reason=reason,
            main=main,
            supporting=supporting,
            gist=gist,
            gist_vec=[float(x) for x in centroid],
            details=details,
            text=full,
            shape=shape,
            surprise_profile=profile,
            laughs=laughs,
            resolved=laughs > 0 or resolution >= tension,
            surprise_debt=debt,
        )
        self.episodes.append(ep)
        self._update_hooks(ep, utts)
        self.log.emit(
            "EpisodeClosed",
            {
                "episode": ep.id,
                "session": session,
                "t_start": ep.t_start,
                "t_end": ep.t_end,
                "reason": reason,
                "main": main,
                "supporting": supporting,
                "hooks": ep.hooks,
                "resolved": ep.resolved,
                "surprise_debt": debt,
                "shape": shape,
            },
            t=ep.t_end,
        )
        self._write(ep, utts)
        return ep

    # ---------- hooks: shared-object slots ----------
    def _update_hooks(self, ep: Episode, utts: list[Utterance]) -> None:
        """A hook is a phrase that recurs across episodes. N-grams that occur in the same lines are one hook
        (fragments of one bit), so occurrences are tracked per line. A hook becomes a shared-object slot after
        hook_min episodes, if it lands (draws a shared reaction, such as a laugh, applause or singing
        along, on its line or the next) at least half the time.
        Phrases that recur without landing (intros, outros) are rituals, not hooks, and stay unpromoted."""
        cur: dict[str, dict[tuple, bool]] = defaultdict(dict)
        for j, u in enumerate(utts):
            landed = u.landed or (j + 1 < len(utts) and utts[j + 1].landed)
            for g in ngrams(tokens(u.text)):
                cur[g][(ep.id, j)] = landed
        for g, occ in cur.items():
            self._gram_occ[g].update(occ)
        touched = set()
        for g in sorted(cur, key=lambda x: -len(x)):
            occ = self._gram_occ[g]
            if len({e for e, _ in occ}) < 2:
                continue
            phrase = self._gram_hook.get(g)
            if phrase is None:
                lines = set(occ)
                for h in self.hooks:
                    hl = set(self._hook_occ[h])
                    if len(lines & hl) >= 0.8 * min(len(lines), len(hl)):
                        phrase = h
                        break
                if phrase is None:
                    phrase = g
                    self.hooks[g] = Hook(phrase=g)
                    self._hook_occ[g] = {}
                self._gram_hook[g] = phrase
            self._hook_occ[phrase].update(occ)
            touched.add(phrase)
        found = []
        for phrase in touched:
            h = self.hooks[phrase]
            by_ep: dict[str, bool] = {}
            for (e, _), landed in sorted(self._hook_occ[phrase].items()):
                by_ep[e] = by_ep.get(e, False) or landed
            h.episodes, h.landed = list(by_ep), list(by_ep.values())
            if (
                not h.is_slot
                and len(h.episodes) >= self.cfg.hook_min
                and sum(h.landed) >= len(h.landed) / 2
            ):
                h.is_slot = True
                self.sheets.setdefault(f"HOOK:{phrase}", Sheet(name=f"HOOK:{phrase}", kind="hook"))
                self.log.emit(
                    "HookPromoted",
                    {"phrase": phrase, "episodes": h.episodes, "landed": h.landed},
                    t=ep.t_end,
                )
            if h.is_slot:
                found.append(phrase)
        ep.hooks = sorted(found)

    # ---------- four-square writes ----------
    def _sheet(self, name: str, kind: str = "person") -> tuple[Sheet, bool]:
        new = name not in self.sheets
        if new:
            self.sheets[name] = Sheet(name=name, kind=kind)
        return self.sheets[name], new

    def _write(self, ep: Episode, utts: list[Utterance]) -> None:
        cfg = self.cfg
        room_laughed = ep.laughs > 0
        slots = list(ep.main) + [ROOM]
        for slot in slots:
            kind = "room" if slot == ROOM else "person"
            sheet, new = self._sheet(slot, kind)
            own = [u for u in utts if u.speaker == slot]
            sheet.utterances += len(own)
            if slot != ROOM:
                sheet.present_for.append({"episode": ep.id, "role": "main"})
            automat_surprised = ep.surprise_profile.get(slot, 0.0) > cfg.write_z
            if slot == ROOM:
                other_surprised = room_laughed
            else:
                # crude estimate of their surprise: a surprise cue in their own lines, or the room laughing
                # while they were in it. A learned estimator replaces this.
                other_surprised = room_laughed or any(shows_surprise(u.text) for u in own)

            # Memory-R1 verbs only; UPDATE names which part of the sheet it edits
            if new:
                op = "ADD"
            elif automat_surprised and other_surprised:
                op = "UPDATE:who+knows"
            elif automat_surprised:
                op = "UPDATE:who"
            elif other_surprised:
                op = "UPDATE:knows"
            else:
                op = "NOOP"

            if op in ("ADD", "UPDATE:who", "UPDATE:who+knows") and own:
                v = embed([" ".join(u.text for u in own)])[0]
                if sheet.style_vec is None:
                    sheet.style_vec = [float(x) for x in v]
                else:
                    sheet.style_vec = [0.8 * a + 0.2 * float(b) for a, b in zip(sheet.style_vec, v)]
                m = float(np.mean([u.surprisal for u in own]))
                sheet.mean_surprisal = (
                    m if sheet.updates == 0 else 0.8 * sheet.mean_surprisal + 0.2 * m
                )
                sheet.updates += 1
            if op in ("UPDATE:knows", "UPDATE:who+knows") or (op == "ADD" and other_surprised):
                if ep.id not in sheet.knows_episodes:
                    sheet.knows_episodes.append(ep.id)
                for h in ep.hooks:
                    if h not in sheet.knows_hooks:
                        sheet.knows_hooks.append(h)
            ep.writes.append(
                {
                    "slot": slot,
                    "op": op,
                    "automat_surprised": automat_surprised,
                    "other_surprised": other_surprised,
                }
            )
            if op == "ADD":
                self.log.emit(
                    "SlotCreated", {"slot": slot, "kind": kind, "episode": ep.id}, t=ep.t_end
                )
            elif op != "NOOP":
                self.log.emit("SlotUpdated", {"slot": slot, "op": op, "episode": ep.id}, t=ep.t_end)
        for name in ep.supporting:
            if name in self.sheets:
                self.sheets[name].present_for.append({"episode": ep.id, "role": "supporting"})
        # AUTOMAT's own slot: it heard the episode, so it knows it. Listening to a recording it took no action,
        # so its controllability over the other slots is zero: the parasocial condition, logged as such.
        me, new = self._sheet(SELF, "self")
        me.present_for.append({"episode": ep.id, "role": "listener"})
        if ep.id not in me.knows_episodes:
            me.knows_episodes.append(ep.id)
        for h in ep.hooks:
            if h not in me.knows_hooks:
                me.knows_hooks.append(h)
        ep.writes.append(
            {
                "slot": SELF,
                "op": "ADD" if new else "UPDATE:knows",
                "automat_surprised": False,
                "other_surprised": False,
                "actions": 0,
            }
        )

    # ---------- usefulness ----------
    def fading(self, min_retrievals: int = 3) -> list[Episode]:
        """Episodes retrieved often enough to judge that saved no surprise: candidates to forget, or to leave to
        the slow model once it predicts them. A person approves any deletion; this only proposes."""
        return [e for e in self.episodes if e.retrieved >= min_retrievals and e.usefulness <= 0]

    # ---------- privacy ----------
    def forget(self, name: str) -> int:
        """'Forget me': delete the sheet, every episode they spoke in, and their name in the rest.
        Returns the number of episodes removed. The sheet is the source of truth, so nothing derived survives."""
        name = name.upper()
        if self.sheets.pop(name, None) is not None:
            self.log.emit("SlotDeleted", {"slot": name, "reason": "forget"})
        keep, removed = [], 0
        for ep in self.episodes:
            if name in ep.main:
                removed += 1
                continue
            if name in ep.supporting:
                ep.supporting.remove(name)
                for field_ in ("text", "gist"):
                    setattr(
                        ep,
                        field_,
                        getattr(ep, field_)
                        .replace(name.title(), "[forgotten]")
                        .replace(name, "[forgotten]"),
                    )
                ep.details = [d.replace(name.title(), "[forgotten]") for d in ep.details]
            keep.append(ep)
        gone = {e.id for e in self.episodes} - {e.id for e in keep}
        self.episodes = keep
        for s in self.sheets.values():
            s.present_for = [p for p in s.present_for if p["episode"] not in gone]
            s.knows_episodes = [e for e in s.knows_episodes if e not in gone]
        for occ_map in list(self._gram_occ.values()) + list(self._hook_occ.values()):
            for key in [k for k in occ_map if k[0] in gone]:
                del occ_map[key]
        return removed

    def anonymize(self, name: str) -> int:
        """End a guest's night: delete their sheet and take their name out of every episode, keeping the shared
        moments for everyone else. Returns the number of episodes touched. 'Forget me' (forget) is stricter."""
        name = name.upper()
        if self.sheets.pop(name, None) is not None:
            self.log.emit("SlotDeleted", {"slot": name, "reason": "end_of_night"})
        pat = re.compile(rf"\b{re.escape(name)}\b", re.I)
        touched = 0
        for ep in self.episodes:
            if name not in ep.main and name not in ep.supporting:
                continue
            touched += 1
            ep.main = sorted({"GUEST" if m == name else m for m in ep.main})
            ep.supporting = [x for x in ep.supporting if x != name]
            ep.text = re.sub(rf"^{re.escape(name)}:", "GUEST:", ep.text, flags=re.M)
            ep.text = pat.sub("a guest", ep.text)
            ep.gist = pat.sub("a guest", ep.gist.replace(f"{name}:", "GUEST:"))
            ep.details = [pat.sub("a guest", d.replace(f"{name}:", "GUEST:")) for d in ep.details]
            for w in ep.writes:
                if w["slot"] == name:
                    w["slot"] = "GUEST"
        return touched

    def end_night(self, named: set[str] | None) -> None:
        """Guests end with the night: their sheets are deleted and their names taken out of the episodes."""
        if named is None:
            return
        for s in list(self.sheets.values()):
            if s.kind == "person" and s.name not in named and s.name != "GUEST":
                self.anonymize(s.name)

    # ---------- persistence: readable files ----------
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        if (folder / "sheets").exists():
            shutil.rmtree(folder / "sheets")
        (folder / "sheets").mkdir(parents=True, exist_ok=True)
        for s in self.sheets.values():
            d = asdict(s)
            d["style_vec"] = None if s.style_vec is None else "[vector, regenerated from episodes]"
            safe = s.name.replace(":", "_").replace(" ", "_").replace("/", "_")
            (folder / "sheets" / f"{safe}.json").write_text(json.dumps(d, indent=2))
        with open(folder / "episodes.jsonl", "w") as f:
            for ep in self.episodes:
                d = asdict(ep)
                d.pop("gist_vec")
                f.write(json.dumps(d) + "\n")
        (folder / "hooks.json").write_text(
            json.dumps(
                {g: {**asdict(h), "wear": h.wear} for g, h in self.hooks.items() if h.is_slot},
                indent=2,
            )
        )

    @classmethod
    def load(cls, folder: str | Path, cfg: Config | None = None) -> MemoryStore:
        folder = Path(folder)
        st = cls(cfg)
        for p in sorted((folder / "sheets").glob("*.json")):
            d = json.loads(p.read_text())
            d["style_vec"] = None
            st.sheets[d["name"]] = Sheet(**d)
        for line in (folder / "episodes.jsonl").read_text().splitlines():
            d = json.loads(line)
            d["gist_vec"] = [
                float(x) for x in embed([d["text"]])[0]
            ]  # derived, rebuilt from the text
            ep = Episode(**d)
            st.episodes.append(ep)
            lines = [ln.split(": ", 1)[-1] for ln in ep.text.splitlines()]
            for j, line in enumerate(lines):
                for g in ngrams(tokens(line)):
                    st._gram_occ[g][(ep.id, j)] = (
                        False  # per-line laughter is not stored; hooks.json keeps it
                    )
        if (folder / "hooks.json").exists():
            for g, d in json.loads((folder / "hooks.json").read_text()).items():
                d.pop("wear", None)
                if "laughed" in d:  # stores written before hooks counted any shared reaction
                    d["landed"] = d.pop("laughed")
                st.hooks[g] = Hook(**d)
                st._hook_occ[g] = {(e, -1): l for e, l in zip(d["episodes"], d["landed"])}
                st._gram_hook[g] = g
        return st
