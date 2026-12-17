"""Ported from automat-memory's tests, plus the common-format reader."""

import math
from pathlib import Path

from automat.data import Line, Session
from automat.memory import (
    MemoryStore,
    build,
    evaluate,
    from_session,
    from_word_labels,
    read_sessions,
    read_text_transcript,
    retrieve,
)
from automat.memory.surprise import ContentModel
from automat.memory.types import Utterance
from automat.schema import read_events

DATA = Path(__file__).parent / "data" / "memory_demo"


def test_transcript_parsing_attaches_laughter():
    utts = read_text_transcript(DATA / "ep01.txt")
    assert utts[0].speaker == "DANA" and utts[0].t == 0.0
    laughed = [u for u in utts if u.laugh]
    assert laughed and all("[laughter]" not in u.text for u in utts)


def test_standup_word_labels_become_utterances():
    words = [
        {"word": w, "start": i, "end": i + 0.5, "laugh": w == "run."}
        for i, w in enumerate(
            [
                "I",
                "would",
                "put",
                "a",
                "frill",
                "on",
                "it",
                "and",
                "run.",
                "Then",
                "I",
                "sat",
                "down.",
            ]
        )
    ]
    utts = from_word_labels(words, session="set1")
    assert len(utts) == 2 and utts[0].laugh and not utts[1].laugh


def test_untrained_model_is_surprised():
    assert (
        min(ContentModel().surprisal("hello there")) > 10
    )  # bits; an empty model must not be certain


def test_pipeline_segments_writes_and_hooks():
    st, results = build(read_sessions(DATA))
    eps = [e for r in results for e in r.episodes]
    assert len(eps) > len(results)  # more than one episode per session
    assert any(e.boundary_reason.startswith("surprise:") for e in eps)
    ops = {w["op"] for e in eps for w in e.writes}
    assert "ADD" in ops and ({"UPDATE:knows", "UPDATE:who+knows"} & ops)
    assert all(
        op.split(":")[0] in {"ADD", "UPDATE", "DELETE", "NOOP"} for op in ops
    )  # Memory-R1 verbs only
    types = {ev["type"] for ev in st.store.log.events}
    assert {"EpisodeClosed", "SlotCreated", "SlotUpdated", "HookPromoted", "SurprisePeak"} <= types
    promoted = [h for h in st.store.hooks.values() if h.is_slot]
    assert any("frill" in h.phrase for h in promoted)
    assert not any(
        "small hours" in h.phrase for h in promoted
    )  # rituals that never land are not hooks
    maya = st.store.sheets["MAYA"]
    assert any(e.startswith("ep03") for e in maya.knows_episodes)
    assert all(len(e.shape) == 8 for e in eps)


def test_retrieval_character_route_adds_candidates():
    st, _ = build(read_sessions(DATA))
    got = retrieve(st.store, {"MAYA"}, cue_text="", k=2)
    assert any("MAYA" in e.main for e in got)


def test_save_load_and_forget(tmp_path):
    st, _ = build(read_sessions(DATA))
    st.store.save(tmp_path)
    assert (tmp_path / "sheets" / "MAYA.json").exists()
    loaded = MemoryStore.load(tmp_path)
    assert len(loaded.episodes) == len(st.store.episodes)
    removed = loaded.forget("MAYA")
    assert removed > 0 and "MAYA" not in loaded.sheets
    assert all("MAYA" not in e.main and "MAYA" not in e.supporting for e in loaded.episodes)
    loaded.save(tmp_path)
    assert not (tmp_path / "sheets" / "MAYA.json").exists()


def test_guests_end_with_the_night():
    sessions = read_sessions(DATA)
    st, results = build(sessions[2:3], named={"DANA", "RAY"})
    assert "MAYA" not in st.store.sheets
    assert len(st.store.episodes) == len(results[0].episodes)  # the shared moments stay
    assert all("maya" not in e.text.lower() and "MAYA" not in e.main for e in st.store.episodes)
    assert any("GUEST" in e.main for e in st.store.episodes)


def test_memory_lowers_surprise_on_callback_lines():
    rows = evaluate(read_sessions(DATA))
    for r in rows:
        assert r["full"] < r["none"]
        assert math.isnan(r["cb_none"]) or r["cb_full"] < r["cb_none"]


def test_retrieval_credit_is_tracked():
    st, _ = build(read_sessions(DATA))
    used = [e for e in st.store.episodes if e.retrieved]
    assert used, "retrieved episodes should carry credit"
    assert any(e.usefulness != 0 for e in used)


def test_automat_has_a_listener_slot():
    st, _ = build(read_sessions(DATA))
    me = st.store.sheets["AUTOMAT"]
    assert me.kind == "self" and len(me.knows_episodes) == len(st.store.episodes)
    assert all(p["role"] == "listener" for p in me.present_for)


def test_reads_the_common_format():
    session = Session(
        id="ep-1",
        show="small-hours",
        genre="podcast",
        source="test",
        lines=[
            Line(t_start=0, speaker="dana", text="hi", laugh=True),
            Line(t_start=1, speaker="ray", text=" "),
        ],
    )
    (u,) = from_session(session)
    assert u.speaker == "DANA" and u.laugh and u.session == "ep-1"


def test_events_validate_against_the_schema(tmp_path):
    from automat.memory.events import EventLog

    log = EventLog(tmp_path / "events.jsonl")
    log.emit("EpisodeClosed", {"episode": "e1", "laughs": 2}, t=1.0)
    (e,) = read_events(tmp_path / "events.jsonl")
    assert e.type == "EpisodeClosed" and e.payload["laughs"] == 2


def test_hooks_land_on_any_shared_reaction():
    """A chorus the room sings back counts as landing, the same as a laugh."""
    chorus = "we will keep the lights on all night"
    sessions = [
        [
            Utterance(session=f"show{n}", t=float(i), speaker="BAND", text=text, reaction=reaction)
            for i, (text, reaction) in enumerate(
                [("good evening everybody", None), (chorus, "singing"), ("thank you so much", None)]
            )
        ]
        for n in range(3)
    ]
    st, _ = build(sessions)
    promoted = [h for h in st.store.hooks.values() if h.is_slot]
    assert any("lights" in h.phrase for h in promoted)
    assert all(not any(u.laugh for u in s) for s in sessions)


def test_common_format_reactions():
    line = Line(t_start=0, speaker="A", text="hi", laugh=True)
    assert line.reaction == "laughter" and line.landed
    sung = Line(t_start=0, speaker="A", text="la", reaction="singing")
    assert sung.landed and not sung.laugh
    session = Session(id="s", show="x", genre="live", source="t", lines=[sung])
    (u,) = from_session(session)
    assert u.landed and u.reaction == "singing"
