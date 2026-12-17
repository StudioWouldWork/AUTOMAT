"""Stage 2 loop: online predictors, episodes, skills and the agent, on a toy world."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from automat.game.agent import Agent, AgentConfig
from automat.game.episodes import EpisodeStore
from automat.game.predict import CountModel, SlotPredictors, transitions
from automat.game.skills import SkillBook, count_runs, mdl_gain
from automat.game.state import GameState


def st(step: int, x: int, y: int = 0, map_id: int = 1, text: str = "") -> GameState:
    return GameState(step, map_id, x, y, (), 0, None, 0, 0, 0, 0, 0, text)


class Corridor:
    """A 10-tile corridor: left and right move, walls at both ends, a sign at x=9."""

    def __init__(self) -> None:
        self.s = st(0, 0)

    def act(self, a: str) -> GameState:
        x = self.s.x + (a == "right") - (a == "left")
        x = min(max(x, 0), 9)
        text = "A sign!" if x == 9 and a == "a" else ""
        self.s = st(self.s.step + 1, x, text=text)
        return self.s


def test_count_model_learns_and_backs_off():
    m = CountModel(n_outcomes=8)
    before = m.prob("fine", "coarse", "y")
    for _ in range(10):
        m.update("fine", "coarse", "y")
    assert m.prob("fine", "coarse", "y") > 0.8 > before
    assert m.prob("new fine", "coarse", "y") > 0.4  # the coarse context carries over
    m.decay(0.01)
    assert m.prob("fine", "coarse", "y") < 0.8


def test_surprise_falls_on_repeats():
    pred = SlotPredictors()
    first, last = [], []
    for rep in range(6):
        prev = st(0, 0)
        for x in range(1, 9):
            cur = st(x, x)
            s = pred.step(transitions(prev, "right", cur))["map"]
            (first if rep == 0 else last).append(s)
            prev = cur
    assert np.mean(last) < np.mean(first) / 3


def test_episodes_cut_at_hard_edges_and_recall_by_place():
    store = EpisodeStore(min_len=2)
    pred = SlotPredictors()
    prev = st(0, 0)
    for i in range(1, 12):
        cur = st(i, i % 5, map_id=1 if i < 6 else 2)
        changes = []
        if cur.map_id != prev.map_id:
            from automat.game.events import Change

            changes = [Change("map_entered", "map", cur.map_id)]
        ts = transitions(prev, "right", cur)
        store.observe(i, cur.map_id, "", ts, pred.step(ts), changes)
        prev = cur
    assert [e.places for e in store.kept] == [{1}]
    assert store.recall(1)[0].transitions and store.recall(3) == []


def test_noise_never_nucleates_but_a_habit_does():
    rng = np.random.default_rng(0)
    opts = ["a", "b", "c", "d", "e", "f"]
    noise = SkillBook(vocab=6, window=600)
    for i in range(1200):
        noise.observe(str(rng.choice(opts)), i)
    assert noise.skills == {}
    habit = SkillBook(vocab=6, window=600)
    for i in range(1200):
        tok = ["a", "b", "c"][i % 3] if i % 9 < 6 else str(rng.choice(opts))
        habit.observe(tok, i)
    assert (
        ("a", "b", "c") in habit.skills
        or ("b", "c", "a") in habit.skills
        or (
            "c",
            "a",
            "b",
        )
        in habit.skills
    )
    for i in range(1200, 3000):  # the habit stops: its skill dissolves
        habit.observe(str(rng.choice(opts)), i)
    assert habit.skills == {} and habit.dissolved


def test_mdl_gain_matches_the_lean_threshold():
    assert count_runs(list("ababab"), 2)[("a", "b")] == 3
    g1, g2 = mdl_gain(10, 3, 6, 0, 100), mdl_gain(11, 3, 6, 0, 100)
    assert g2 > g1  # linear in uses, as in pattern_nucleates_iff


def test_agent_plays_and_learns_the_corridor():
    world = Corridor()
    agent = Agent(AgentConfig(memory=True), seed=0)
    early = agent.play(world.s, world.act, 60)
    late = agent.play(world.s, world.act, 60)
    s_early = np.mean([r.surprise["map"] for r in early])
    s_late = np.mean([r.surprise["map"] for r in late])
    assert s_late < s_early
    assert agent.summary()["episodes_kept"] >= 1


def test_fight_only_in_battle():
    from automat.game.options import available

    assert "fight" not in available(st(0, 0)) and "run" not in available(st(0, 0))
    assert "fight" in available(GameState(0, 1, 0, 0, (), 1, None, 0, 0, 0, 0, 0))


def test_frontier_planning_covers_the_corridor():
    world = Corridor()
    agent = Agent(AgentConfig(epsilon=0.0), seed=0)
    agent.play(world.s, world.act, 120)
    assert {p[1] for p in agent.visits} == set(range(10))
    assert agent.frontier_option(world.s) is None  # nothing left untried


def test_jepa_writer_chunks_frames_actions_and_ram(tmp_path):
    import numpy as np

    from automat.game.journey import DataWriter

    w = DataWriter(tmp_path, chunk=3)
    frame = np.zeros((144, 160, 4), dtype=np.uint8)
    for i in range(7):
        w.add(frame, "up", st(i, 1, i, 2))
    w.flush()
    files = sorted(tmp_path.glob("chunk*.npz"))
    assert [f.name for f in files] == ["chunk0000.npz", "chunk0001.npz", "chunk0002.npz"]
    d = np.load(files[0])
    assert d["frames"].shape == (3, 144, 160)
    assert d["ram"][1][:3].tolist() == [2, 1, 1]  # map, x, y
    assert w.n_steps == 7


def mon_state(x: int, hp: int, battle: int = 0, map_id: int = 1, level: int = 5) -> GameState:
    from automat.game.state import PartyMon

    m = PartyMon("mon:1:1", 0, 153, "BULBASAUR", level, hp, 30, 0, (33,), 0)
    return GameState(0, map_id, x, 0, (m,), battle, None, 0, 0, 0, 0, 0)


def test_drives_learn_that_fighting_at_low_hp_ends_in_fainting():
    from automat.game.drives import Drives
    from automat.game.events import Change

    d = Drives()
    for _ in range(5):
        d.observe(mon_state(0, 5), "up", "walk_up", mon_state(0, 5, battle=1), [])
        d.observe(
            mon_state(0, 5, battle=1),
            "a",
            "fight",
            mon_state(0, 0, battle=1),
            [Change("fainted", slot="mon:1:1")],
        )
        d.observe(mon_state(0, 25), "up", "walk_up", mon_state(0, 25, battle=1), [])
        d.observe(mon_state(0, 25, battle=1), "a", "run", mon_state(0, 25), [])
    low = mon_state(0, 5, battle=1)
    assert d.p_faint(low, "fight") > 0.7
    assert d.p_faint(mon_state(0, 25, battle=1), "run") < 0.1
    assert d.map_danger(1, 0) > d.map_danger(1, 2) == 0.0
    assert d.p_faint(mon_state(0, 5), "fight") == 0.0  # no risk outside a battle


def test_heal_place_is_learned_and_walked_back_to():
    a = Agent(AgentConfig(epsilon=0.0), seed=0)
    for x in range(4):  # it learns a corridor x = 0..4 on map 1
        a.edges[((1, x, 0), "right")] = (1, x + 1, 0)
        a.edges[((1, x + 1, 0), "left")] = (1, x, 0)
    a.drives.facing = "up"
    a.drives.observe(mon_state(0, 5), "a", "a", mon_state(0, 30), [])
    assert a.drives.heals == {(1, 0, 0): "up"}
    assert a.choose(mon_state(3, 5)) == "step_left"  # low HP: back toward the heal place
    assert a.choose(mon_state(0, 5)) == "a"  # there, facing the right way: press A
    a.drives.facing = "down"
    assert a.choose(mon_state(0, 5)) == "up"  # facing away: one short press turns it
    for _ in range(8):
        a.choose(mon_state(0, 5))
    assert a.drives.heals == {}  # failed too often: dropped


def test_a_door_whose_warp_shows_late_is_not_a_wall():
    a = Agent(AgentConfig(), seed=0)
    mat = st(0, 3, 7, map_id=39)
    a.feel(mat, "down", mat, "step_down")  # the press: still on the mat, the fade has begun
    outside = st(2, 5, 5, map_id=0)
    a.feel(mat, "a", outside, "a")  # the warp shows a step later
    assert a.edges[((39, 3, 7), "down")] == (0, 5, 5)


def test_a_wall_needs_three_blocked_presses():
    a = Agent(AgentConfig(), seed=0)
    s = st(0, 1, 1)
    for _ in range(2):
        a.feel(s, "up", s, "step_up")
    assert ((1, 1, 1), "up") not in a.edges  # could have been a turn or an NPC
    a.feel(s, "up", s, "step_up")
    assert a.edges[((1, 1, 1), "up")] == (1, 1, 1)


def test_jepa_transitions_never_cross_runs_and_hold_out_a_map():
    import numpy as np

    from automat.game.jepa import kinds, split, transitions

    def run(n: int, map_id: int) -> dict[str, np.ndarray]:
        ram = np.zeros((n, 24), dtype=np.int32)
        ram[:, 0] = map_id
        ram[:, 1] = np.arange(n)  # walks right every step
        return {
            "frames": np.zeros((n, 72, 80), np.uint8),
            "actions": np.zeros(n, np.int64),
            "ram": ram,
        }

    t = transitions([run(5, 0), run(4, 39)])
    assert len(t["src"]) == 4 + 3  # n - 1 per run
    assert not np.any((t["src"] < 5) & (t["dst"] >= 5))  # no pair spans the two runs
    parts = split(t, holdout_map=39, val_share=0.25)
    assert len(parts["holdout"]) == 3 and len(parts["train"]) == 3 and len(parts["val"]) == 1
    assert kinds(t, parts["train"])["walk"].all()


def test_a_move_that_keeps_failing_is_forgotten():
    a = Agent(AgentConfig(forget_failed=True), seed=0)
    s, right = st(0, 1, 1), st(1, 2, 1)
    a.feel(s, "right", right, "step_right")
    assert a.edges[((1, 1, 1), "right")] == (1, 2, 1)
    for _ in range(3):  # a ledge it jumped once, now blocked: forgotten, to be relearned
        a.feel(s, "right", s, "step_right")
    assert ((1, 1, 1), "right") not in a.edges


def test_heading_to_heal_gives_up_after_a_while():
    a = Agent(AgentConfig(epsilon=0.0), seed=0)
    a.edges[((1, 1, 0), "left")] = (1, 0, 0)
    a.drives.heals[(1, 0, 0)] = "up"
    low = mon_state(1, 3)
    modes = []
    for _ in range(305):
        a.choose(low)
        modes.append(a.mode)
    assert modes[0] == "heal" and modes[-1] != "heal"


def test_swap_scores_a_signal_that_marks_events():
    from automat.game.swap import analyse, auc

    assert auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auc(np.array([1.0]), np.array([1.0])) == 0.5
    rows = []
    for i in range(400):
        prev = [5, i % 10, 0, 0] + [0] * 20
        cur = [5, (i + 1) % 10, 0, 0] + [0] * 20
        event = i % 20 == 0
        if event:
            cur[0] = 6  # a map change
        rows.append({"ram_prev": prev, "ram_cur": cur, "count": 1.0, "jepa": 5.0 if event else 0.1})
    r = analyse(rows, train_maps={1})
    assert r["jepa"]["event_auc_new_maps"] == 1.0
    assert r["count"]["event_auc_new_maps"] == 0.5


def test_using_a_door_many_times_never_forgets_it():
    a = Agent(AgentConfig(), seed=0)
    mat, outside = st(0, 3, 7, map_id=39), st(2, 5, 5, map_id=0)
    room = st(1, 3, 6, map_id=39)
    a.feel(mat, "up", room, "step_up")  # it knows up from the mat leads into the room
    for _ in range(5):
        a.feel(mat, "down", mat, "step_down")  # the press shows no move yet
        a.feel(mat, "up", mat, "step_up")  # the next press is swallowed by the fade
        a.feel(mat, "up", outside, "step_up")  # the warp lands
    assert a.edges[((39, 3, 7), "down")] == (0, 5, 5)
    assert a.edges[((39, 3, 7), "up")] == (39, 3, 6)  # not forgotten, not credited with the door


def test_video_clips_stay_inside_their_run():
    from automat.game.jepa import transitions

    def run(n: int) -> dict[str, np.ndarray]:
        return {
            "frames": np.zeros((n, 72, 80), np.uint8),
            "actions": np.zeros(n, np.int64),
            "ram": np.zeros((n, 24), np.int32),
        }

    t = transitions([run(6), run(5)], context=4)
    assert len(t["src"]) == (6 - 4) + (5 - 4)
    starts = np.array([0, 6])
    for s in t["src"]:  # every source clip's oldest frame is in the same run
        assert starts[starts <= s].max() <= s - 3


def test_slam_closes_loops_on_a_corridor():
    from automat.game.slam import SlamConfig, build_map, score

    rng = np.random.default_rng(0)
    looks = rng.normal(size=(5, 16))  # five places, each with its own look
    walk = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2] * 4)
    vecs = looks[walk] + 0.01 * rng.normal(size=(len(walk), 16))
    ids = build_map(vecs, threshold=0.05)
    assert ids.max() + 1 == 5  # every return is recognised, no new places
    r = score(ids, walk, SlamConfig(data="", pairs=2000, routes=50))
    assert r["precision"] == 1.0 and r["recall"] == 1.0


class _FakeGame:
    """A 6-tile corridor on map 12 whose right end leads to map 1 (the goal)."""

    def __init__(self, rom: str, fresh: bool = False, sound: bool = False):
        self.x, self.map, self.n = 0, 12, 0
        self.audio, self.sample_rate = np.zeros((400, 2), np.int8), 48000

    def _state(self) -> GameState:
        lead = mon_state(0, 30).party
        return GameState(self.n, self.map, self.x, 0, lead, 0, None, 0, 0, 0, 0, 0)

    def state(self) -> GameState:
        return self._state()

    def act(self, button: str) -> GameState:
        self.n += 1
        if self.map == 12 and button == "right":
            self.x += 1
            if self.x > 5:
                self.map, self.x = 1, 0
        elif self.map == 12 and button == "left":
            self.x = max(0, self.x - 1)
        return self._state()

    def screen(self) -> np.ndarray:
        f = np.zeros((144, 160, 3), np.uint8)
        f[:, self.x * 20 : self.x * 20 + 20] = 200
        return f

    def save(self) -> bytes:
        return b""

    def close(self) -> None:
        pass


def test_journey_reaches_the_goal_and_logs_true_maps(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey

    monkeypatch.setattr(emu, "Game", _FakeGame)
    r = journey(JourneyConfig(rom="x", start_state="", out=str(tmp_path), options=500))
    assert r["reached_goal_at_step"] is not None
    assert "Viridian City" in r["maps"]


def test_journey_with_audio_scores_the_audio_signals(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey

    monkeypatch.setattr(emu, "Game", _FakeGame)
    r = journey(JourneyConfig(rom="x", start_state="", out=str(tmp_path), options=200, audio=True))
    assert r["audio"]["sounds"] == 1  # the fake game is silent
    assert "audio" in r["swap"] and "flux" in r["swap"]


def test_splits_golds_and_sum_of_best():
    from automat.game.attempts import best, segments, splits

    assert splits({"12": 100, "1": 400}, (12, 1)) == [100, 400]
    assert splits({"12": 100}, (12, 1)) == [100, None]
    assert segments([100, 400]) == [100, 300]
    assert segments([100, None]) == [100, None]
    assert best([[100, 300], [150, 200], [120, None]]) == [100, 200]


def test_attempts_keep_one_agent_and_log_splits(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.attempts import AttemptsConfig, run_attempts
    from automat.game.journey import JourneyConfig

    monkeypatch.setattr(emu, "Game", _FakeGame)
    jc = JourneyConfig(rom="x", start_state="", out=str(tmp_path), options=500)
    r = run_attempts(AttemptsConfig(jc, attempts=3, milestones=(1,)))
    times = [a["splits"][0] for a in r["attempts"]]
    assert all(t is not None for t in times)
    assert r["personal_best"] == min(times)


def test_two_places_with_the_same_ways_out_are_merged():
    a = Agent(AgentConfig(merge_places=True), seed=0)
    up, left = st(0, 1, 0, map_id=0), st(0, 2, 0, map_id=0)  # one tile seen two ways: places 1, 2
    above, west = st(0, 5, 0, map_id=0), st(0, 6, 0, map_id=0)
    for p in (up, left):
        a.feel(p, "up", above, "step_up")
        a.feel(p, "left", west, "step_left")
    assert a.canon((0, 2, 0)) == a.canon((0, 1, 0))
    assert a.merges == 1
    one = a.canon((0, 1, 0))
    assert a.edges[(one, "up")] == (0, 5, 0)
    assert all(nxt != (0, 2, 0) or one == (0, 2, 0) for nxt in a.edges.values())


def test_audio_surprise_habituates_and_flags_a_new_sound():
    from automat.game.audio import AudioSurprise, features

    rng = np.random.default_rng(0)
    t = np.arange(1600) / 48000

    def tone(hz: float) -> np.ndarray:
        x = (60 * np.sin(2 * np.pi * hz * t) + rng.normal(0, 1, len(t))).astype(np.int8)
        return np.stack([x, x], axis=1)

    ears = AudioSurprise()
    quiet = np.zeros((1600, 2), np.int8)
    first = [ears.hear(features(s)) for s in (tone(440), quiet) * 3]
    later = [ears.hear(features(s)) for s in (tone(440), quiet) * 20][-4:]
    assert max(later) < max(first)
    assert ears.hear(features(tone(3000))) > max(later)  # a sound it has never heard
    assert ears.n == 3  # silence, 440 Hz, 3 kHz


def test_cut_score_counts_cuts_just_after_events():
    from automat.game.journey import cut_score

    r = cut_score(cuts=[12, 50, 103], marks=[10, 100, 200])
    assert r == {"cuts": 3, "events": 3, "precision": 0.667, "recall": 0.667}


def test_senses_cut_drops_ram_edges(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey

    monkeypatch.setattr(emu, "Game", _FakeGame)
    cfg = JourneyConfig(
        rom="x", start_state="", out=str(tmp_path), options=200, audio=True, senses_cut=True
    )
    r = journey(cfg)
    assert r["episode_cuts"]["cuts"] >= 1  # the first episode
    assert "senses" in r["swap"]


def _bar_run(folder, n: int, seed: int) -> None:
    """Synthetic screens: a battle draws a dark band at the top and an HP bar whose length is
    the lead's HP fraction."""
    rng = np.random.default_rng(seed)
    frames = np.full((n, 144, 160), 200, np.uint8)
    ram = np.zeros((n, 26), np.int64)
    for i in range(n):
        frames[i] += rng.integers(0, 20, (144, 160)).astype(np.uint8)
        if rng.random() < 0.5:
            frac = rng.random()
            frames[i, :20] = 40
            frames[i, 80:84, 80 : 80 + int(64 * frac)] = 0
            ram[i, 3], ram[i, 6], ram[i, 24] = 1, round(frac * 40), 40
            ram[i, 22], ram[i, 25] = 10, 20
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "chunk0000.npz", frames=frames, actions=np.zeros(n), ram=ram)


def test_reader_reads_battle_and_hp_bar_off_the_screen(tmp_path):
    from automat.game.reader import ReaderConfig, ScreenReader, train

    _bar_run(tmp_path / "a" / "jepa", 600, 0)
    _bar_run(tmp_path / "b" / "jepa", 200, 1)
    r = train(
        ReaderConfig(
            data=(str(tmp_path / "a"),), val=(str(tmp_path / "b"),), out=str(tmp_path / "r")
        )
    )
    assert r["battle"]["pixels"] > 0.95
    assert r["hp"]["pixels"] < r["hp"]["mean_bar"] / 2
    screen = np.full((144, 160, 3), 205, np.uint8)
    screen[:20] = 40
    screen[80:84, 80:112] = 0  # half a bar
    got = ScreenReader(tmp_path / "r" / "reader.npz").read(screen)
    assert got["battle"] > 0.5 and abs(got["hp"] - 0.5) < 0.2


def test_journey_with_a_reader_reports_its_agreement(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey
    from automat.game.reader import ReaderConfig, train

    _bar_run(tmp_path / "a" / "jepa", 300, 0)
    train(ReaderConfig(data=(str(tmp_path / "a"),), out=str(tmp_path / "r")))
    monkeypatch.setattr(emu, "Game", _FakeGame)
    cfg = JourneyConfig(
        rom="x",
        start_state="",
        out=str(tmp_path / "j"),
        options=100,
        reader=str(tmp_path / "r" / "reader.npz"),
    )
    r = journey(cfg)
    assert 0.0 <= r["reader"]["battle_agreement"] <= 1.0


def test_errands_listen_again_and_retry_the_wall_after_a_story_change():
    from dataclasses import replace

    from automat.game.agent import Agent, AgentConfig

    agent = Agent(AgentConfig(errands=True, drives=True), seed=0)
    here = mon_state(3, 30)
    for _ in range(3):  # someone stands in the way: three blocked presses make a wall
        agent.feel(here, "up", here, "step_up")
    assert agent.edges[((1, 3, 0), "up")] == (1, 3, 0)
    assert agent.choose(here) == "a"  # pokes the new wall once
    agent.feel(here, "a", replace(here, text="You can't pass!"), "a")
    assert agent.talks == {(1, 3, 0): "up"}
    later = replace(here, event_flags=1, flag_bits=frozenset({7}))
    agent.feel(here, "b", later, "b")  # the story moves on
    assert agent.epoch == 1
    assert ((1, 3, 0), "up") not in agent.edges  # the wall in front of them is retried
    assert agent.choose(later) == "a"  # and it goes back to listen


def test_learning_progress_is_counted_place_by_place():
    from collections import deque

    from automat.game.agent import Agent, AgentConfig

    agent = Agent(AgentConfig(region_lp=True, region_window=2), seed=0)
    a, b = (1, 0, 0), (1, 1, 0)
    agent.edges[(a, "right")] = b
    agent.place_surprise[a] = deque([8.0, 8.0, 2.0, 2.0], maxlen=4)  # it is learning here
    agent.place_surprise[b] = deque([1.0, 1.0, 1.0, 1.0], maxlen=4)  # quiet, nothing to learn
    assert agent.place_progress(a) == 6.0 and agent.place_progress(b) == 0.0
    assert agent.region_progress(a) == 6.0  # a and its neighbour b
    assert agent.region_progress(b) == 0.0


def test_a_skill_can_pay_over_a_life_and_not_in_any_window():
    from automat.game.skills import SkillBook, mdl_gain

    book = SkillBook(vocab=12, window=100, every=50, floor=8.0)
    rng = np.random.default_rng(0)
    opts = [f"o{i}" for i in range(12)]
    for step in range(5000):  # a rare habit: a+b once in a while, among noise
        if step % 97 == 0:
            book.observe("a", step)
            book.observe("b", step)
        book.observe(opts[int(rng.integers(12))], step)
    assert ("a", "b") not in book.ever_named
    assert book.lifetime[("a", "b")] >= 50
    assert book.across_tasks()["pays_only_over_a_life"] >= 1
    assert mdl_gain(1, 2, 12, 0, 100, price=0.0) > mdl_gain(1, 2, 12, 0, 100, price=1.0)


def test_story_change_noticed_when_someone_says_something_new():
    from dataclasses import replace

    from automat.game.agent import Agent, AgentConfig

    agent = Agent(AgentConfig(errands=True, story_signal="surprise"), seed=0)
    here = mon_state(3, 30)
    agent.step = 1000
    agent.feel(here, "a", replace(here, text="box:aa"), "a")  # first time: nothing to compare
    assert agent.epoch == 0
    agent.feel(replace(here, text="box:aa"), "b", here, "b")
    agent.step = 2000
    agent.feel(here, "a", replace(here, text="box:aa"), "a")  # same words: nothing new
    assert agent.epoch == 0
    agent.feel(replace(here, text="box:aa"), "b", here, "b")
    agent.feel(here, "a", replace(here, text="box:bb"), "a")  # the same person, new words
    assert agent.epoch == 1


def test_text_token_names_the_same_box_the_same_way():
    from automat.game.reader import text_token

    a = np.full((144, 160, 3), 255, np.uint8)
    a[110:118, 10:60] = 0
    b = a.copy()
    b[110:118, 70:90] = 0
    assert text_token(a) == text_token(a.copy()) != text_token(b)


def test_battle_blind_journey_runs(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey

    monkeypatch.setattr(emu, "Game", _FakeGame)
    r = journey(
        JourneyConfig(rom="x", start_state="", out=str(tmp_path), options=300, battle_blind=True)
    )
    assert r["reached_goal_at_step"] is not None


def test_sleep_falls_in_the_dark_room_and_lets_go():
    world = Corridor()
    agent = Agent(AgentConfig(sleep=True, sleep_floor=50.0, sleep_gap=100), seed=0)
    agent.play(world.s, world.act, 3000)
    assert agent.sleeps, "a flat, low surprise should send it to sleep"
    assert all(b - a > 100 for a, b in zip(agent.sleeps, agent.sleeps[1:], strict=False))
    assert agent.summary()["sleeps"] == agent.sleeps
    awake = Agent(AgentConfig(), seed=0)
    awake.play(world.s, world.act, 3000)
    assert not awake.sleeps


def test_deep_end_journey_runs_on_raw_buttons(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey
    from automat.game.options import RAW

    monkeypatch.setattr(emu, "Game", _FakeGame)
    r = journey(
        JourneyConfig(
            rom="x",
            start_state="",
            out=str(tmp_path),
            options=300,
            raw_buttons=True,
            explore=False,
            drives=False,
            sleep=True,
        )
    )
    assert r["steps"] > 0 and isinstance(r["sleeps"], list)
    assert set(r["skills_across_tasks"]) is not None
    assert set(RAW) == {"up", "down", "left", "right", "a", "b", "start"}


def test_boredom_builds_until_it_flips_and_prunes():
    world = Corridor()
    agent = Agent(AgentConfig(flip="boredom", flip_at=50.0, sleep_floor=50.0), seed=0)
    agent.play(world.s, world.act, 300)
    assert agent.flips and agent.summary()["flips"] == agent.flips


def test_a_still_room_never_flips_on_senses():
    world = Corridor()
    agent = Agent(AgentConfig(flip="senses", flip_at=5.0), seed=0)
    prev = world.s
    for _ in range(500):
        cur = world.act("right")
        agent.feel(prev, "right", cur, "right", {"jepa": 1.0, "audio": 0.5})
        prev = cur
    assert not agent.flips
    for i in range(200):
        cur = world.act("left")
        v = 1.0 + (5.0 if i % 10 == 0 else 0.01 * (i % 3))
        agent.feel(prev, "left", cur, "left", {"jepa": v})
        prev = cur
    assert agent.flips


def test_crib_finds_its_body_and_walls_from_pixels():
    from automat.game.contingency import Contingency

    rng = np.random.default_rng(0)
    c = Contingency()
    world = rng.integers(0, 255, (144, 160, 3)).astype(np.uint8)
    c.reset(world)
    walls = []
    for i in range(200):
        moved = i % 3 != 0
        if moved:
            world = np.roll(world, 8, axis=1)  # the world scrolls past
        frame = world.copy()
        frame[64:80, 64:80] = 255 if i % 2 else 0  # its own sprite steps either way
        walls.append(c.see("left", frame) == (not moved))
    assert np.mean(walls) > 0.95
    assert (8, 8) in c.body()
    assert c.summary()["still_walk_presses"] > 50


def test_grounded_journey_runs(tmp_path, monkeypatch):
    import automat.game.emulator as emu
    from automat.game.journey import JourneyConfig, journey

    monkeypatch.setattr(emu, "Game", _FakeGame)
    r = journey(JourneyConfig(rom="x", start_state="", out=str(tmp_path), options=200, ground=True))
    assert "ground" in r and "walls" in r["ground"]


def test_it_learns_its_own_surprise_and_looks_longer():
    world = Corridor()
    agent = Agent(AgentConfig(look=2, look_margin=0.5), seed=0)
    agent.play(world.s, world.act, 4000)
    errs = agent.meta_err_by_2000
    assert len(errs) >= 2 and errs[-1] <= errs[0]
    assert agent.looks > 0


def test_epiplexity_is_the_learnable_part_above_the_floor():
    from automat.game.epiplexity import Epiplexity

    learnt, noise = Epiplexity(window=100), Epiplexity(window=100)
    rng = np.random.default_rng(0)
    for t in range(1000):
        learnt.add(1.0 + 9.0 * np.exp(-t / 50))  # learns, then sits at 1 bit
        noise.add(float(rng.uniform(0, 10)))  # nothing to learn: all entropy
    a, b = learnt.result(), noise.result()
    assert a["epiplexity_bits"] > 400 and abs(a["entropy_bits_per_step"] - 1.0) < 0.01
    assert abs(b["epiplexity_bits"]) < 0.1 * b["total_bits"] and b["entropy_bits_per_step"] > 4


def test_bands_see_a_slow_tide_drive_fast_ripples():
    from automat.game.bands import analyse, split

    rng = np.random.default_rng(0)
    n = 12000
    t = np.arange(n)
    slow = np.sin(t / 300.0)
    x = 2 + slow + 0.5 * np.abs(slow) * rng.standard_normal(n) + 3 * np.exp(-t / 2000)
    bands = split(x)
    assert set(bands) >= {"b0", "b8"}
    res = analyse({"count": x})
    assert "gates" in res and "direction" in res["count"]
    assert res["count"]["epiplexity"]["b0"]["floor"] > 0


def test_latent_spectra_find_slow_strings_that_carry_the_room():
    from automat.game.latent_spectra import analyse

    rng = np.random.default_rng(0)
    runs = [3000, 3000, 2000]
    n = sum(runs)
    room = np.repeat(rng.integers(0, 4, n // 200 + 1), 200)[:n]  # rooms last 200 steps
    z = rng.standard_normal((n, 40))
    z[:, :8] = room[:, None] + 0.05 * rng.standard_normal((n, 8))  # slow strings: the room
    ram = np.zeros((n, 26), dtype=int)
    ram[:, 0] = room
    res = analyse(z, ram, runs)
    assert res["slow_dims"] >= 8
    assert res["gates"]["C1"]
    assert res["read_slowest_10pct"]["map"] > res["read_fastest_10pct"]["map"]


def test_stale_flip_fires_only_after_flat_learning():
    world = Corridor()
    agent = Agent(AgentConfig(flip="stale", flip_at=200, lp_half=50, prune=0.0), seed=0)
    agent.play(world.s, world.act, 3000)
    assert agent.flips, "a corridor it has learned is a stale basin: the flip must fire"
    assert all(b - a >= 200 for a, b in zip(agent.flips, agent.flips[1:], strict=False))


def test_theory_tests_run_on_a_fake_run(tmp_path):
    from automat.game.theory_tests import run, settle

    z = np.zeros((50, 2))
    z[:, 0] = 3.0  # one sense always agrees with nothing
    assert abs(settle(z)[-1]) < 3.0
    rng = np.random.default_rng(0)
    n = 9000
    maps = np.repeat(np.arange(9), 1000)
    ram_cur = np.zeros((n, 26))
    ram_cur[:, 0] = maps
    ram_prev = np.vstack([ram_cur[:1], ram_cur[:-1]])
    ev = ram_prev[:, 0] != ram_cur[:, 0]
    count = rng.random(n) + 3 * ev
    np.savez(
        tmp_path / "swap_rows.npz",
        ram_prev=ram_prev,
        ram_cur=ram_cur,
        count=count,
        place=count + rng.random(n),
        jepa=rng.random(n),
        audio=np.zeros(n),
        senses=count,
    )
    res = run([str(tmp_path)])
    assert res["loop"]["runs"] and res["flip"]["discoveries"] >= 3


def test_retarget_flip_deletes_nothing():
    world = Corridor()
    agent = Agent(AgentConfig(flip="retarget", flip_at=50, fun_window=20, lp_eps=0.05), seed=0)
    agent.play(world.s, world.act, 2000)
    edges = dict(agent.edges)
    n = len(agent.flips) + agent.held
    assert n > 0, "flat fun in a learned corridor must build pressure to a flip or a hold"
    agent.retarget_now()
    assert agent.edges == edges, "a flip never deletes the map"


def test_learned_flip_weighs_staying_against_leaving():
    world = Corridor()
    agent = Agent(AgentConfig(flip="learned", decide_every=50), seed=0)
    agent.play(world.s, world.act, 2000)
    vals = agent.summary()["flip_values"]
    assert vals and any(k.endswith("stay") for k in vals)


def test_a_led_walk_into_a_wall_gives_up():
    world = Corridor()
    agent = Agent(AgentConfig(flip="learned", explore=False), seed=0)
    here = (1, 9, 0)
    world.s = st(0, 9)
    agent.edges[(here, "right")] = (1, 10, 0)  # a move it believes in, which fails here
    for d in ("up", "down", "left"):
        agent.edges[(here, d)] = here  # walls: the believed move is the only way on
    agent.edges[((1, 10, 0), "up")] = (1, 10, 0)
    agent._target, agent._led = (1, 10, 0), True
    for _ in range(20):
        opt = agent.choose(world.s)
        if agent.mode != "led":
            break
        for _a, cur in __import__("automat.game.options", fromlist=["run_option"]).run_option(
            opt, world.s, world.act
        ):
            world.s = cur
    assert agent.led_giveups >= 1 and (here, "right") not in agent.edges


def test_td_navigator_learns_to_head_for_the_unknown():
    world = Corridor()
    agent = Agent(AgentConfig(navigator="td", epsilon=0.0, replay_every=50), seed=0)
    agent.play(world.s, world.act, 400)
    xs = {p[1] for p in agent.visits}
    assert {0, 9} <= xs  # it walked the whole corridor, end to end
    assert agent.V  # and holds learned values over its own map


def test_slow_level_finds_its_own_rooms_at_jumps():
    agent = Agent(AgentConfig(flip="slow"), seed=0)
    for i in range(200):  # ordinary presses: small jumps, one room
        agent.jump = 1.0 + 0.1 * (i % 3)
        agent._assign_room((0, i, 0))
    agent.jump = 50.0  # a door's fade
    agent._assign_room((0, 999, 0))
    assert agent.room_of[(0, 5, 0)] != agent.room_of[(0, 999, 0)]
    assert agent.room_links[agent.room_of[(0, 5, 0)]] == {agent.room_of[(0, 999, 0)]}
    agent.jump = 1.0
    agent._assign_room((0, 5, 0))  # walking back in: the room it knew
    assert agent._room == agent.room_of[(0, 5, 0)]


def test_slow_level_speaks_only_when_stuck():
    world = Corridor()
    agent = Agent(AgentConfig(flip="slow", flip_at=100, explore=False), seed=0)
    agent.play(world.s, world.act, 3000)
    slow = agent.summary()["slow"]
    assert slow["messages"] <= 3000 // 100
    assert all(b - a >= 100 for a, b in zip(agent.messages, agent.messages[1:], strict=False))


def test_successor_map_is_learned_and_leads_to_a_target():
    world = Corridor()
    agent = Agent(AgentConfig(navigator="sr", replay_every=50), seed=0)
    agent.play(world.s, world.act, 600)
    assert agent.M and agent.M.get((1, 2, 0), {}).get((1, 3, 0), 0.0) > 0
    world.s = st(0, 1)
    opt = agent.sr_option(world.s, (1, 8, 0))
    assert opt == "step_right"


def test_full_message_passing_logs_both_ways():
    world = Corridor()
    cfg = AgentConfig(flip="slow", navigator="sr", flip_at=50, explore=False, fun_window=50)
    agent = Agent(cfg, seed=0)
    agent.play(world.s, world.act, 4000)
    kinds = {m["kind"] for m in agent.msg_log}
    assert "cry" in kinds and "expect" in kinds
    silent = Agent(replace(cfg, slow_silent=True), seed=0)
    w2 = Corridor()
    silent.play(w2.s, w2.act, 2000)
    assert "expect" not in {m["kind"] for m in silent.msg_log}


class Teacher:
    """A partner that knows the corridor: the sign is to the right."""

    def wants_to_talk(self, frames):
        return -1.0

    def answer(self, frames, cry):
        from automat.game.partner import Said

        return Said("right", {"right": 1.0})


def test_a_heard_symbol_gets_its_meaning_from_what_follows():
    from automat.game.partner import Channel

    world = Corridor()
    agent = Agent(AgentConfig(flip="partner", flip_at=30, fun_window=30, explore=False), seed=0)
    channel, teacher = Channel(0), Teacher()
    prev = world.s
    for _ in range(3000):
        if agent.crying:
            agent.hear(channel.symbol["right"])
        opt = agent.choose(prev)
        for a, cur in __import__("automat.game.options", fromlist=["run_option"]).run_option(
            opt, prev, world.act
        ):
            agent.feel(prev, a, cur, opt)
            prev = cur
    kinds = agent.msg_counts
    assert kinds.get("up:cry", 0) >= 1 and kinds.get("down:symbol", 0) >= 1
    assert agent.heard_followed > 0 and agent.sym_q
    assert teacher.answer([], True).word == "right"


def test_both_sides_speak_from_their_own_surprise():
    from automat.game.partner import RandomPartner

    world = Corridor()
    agent = Agent(AgentConfig(flip="partner", flip_at=30, fun_window=30, news_z=1.0), seed=0)
    agent.play(world.s, world.act, 500)
    assert agent.msg_counts.get("up:news", 0) >= 1  # its own surprise, far above its usual
    agent.no_answer({"why": "cry"})
    assert not agent.crying and not agent.news
    agent.hear(3, confidence=0.2)
    assert agent._heard_left == 10  # a less sure sender is listened to for less long
    look = RandomPartner(0).look([])
    assert 0.0 <= look.confidence <= 1.0 and abs(look.probs.sum() - 1) < 1e-9
