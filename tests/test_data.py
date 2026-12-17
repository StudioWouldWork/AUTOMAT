from automat.data import Genre, Line, Session, read_sessions, split_by_show, write_sessions


def session(i: int, show: str, genre: Genre = "podcast") -> Session:
    return Session(
        id=f"{show}-{i}",
        show=show,
        genre=genre,
        source="test",
        lines=[Line(t_start=0, speaker="A", text="hi", laugh=True)],
    )


def test_round_trip(tmp_path):
    sessions = [session(0, "small-hours"), session(1, "comic-x", "standup")]
    write_sessions(sessions, tmp_path / "s.jsonl")
    assert read_sessions(tmp_path / "s.jsonl") == sessions


def test_utterance_events():
    (u,) = session(0, "x").utterance_events()
    assert u.session == "x-0" and u.laugh


def test_split_keeps_shows_whole_and_is_stable():
    sessions = [session(i, f"show{j}") for j in range(50) for i in range(4)]
    a = split_by_show(sessions, seed=7)
    b = split_by_show(list(reversed(sessions)), seed=7)
    for name in ("train", "dev", "test"):
        assert a.shows(name) == b.shows(name)
    assert not (a.shows("train") & a.shows("test"))
    assert not (a.shows("dev") & a.shows("test"))
    assert len(a.train) + len(a.dev) + len(a.test) == len(sessions)
    assert a.test and a.dev and a.train
