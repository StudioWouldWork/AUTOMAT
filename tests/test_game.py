"""Pokémon Red reader, events, text line, sheets and learning progress, on synthetic memory."""

from __future__ import annotations

import numpy as np

from automat.game import PartySheets, StuckWatch, diff, learning_progress, read_state, render
from automat.game import ram as R
from automat.game.charmap import decode, encode
from automat.game.policy import BiasedRandom
from automat.game.progress import ProgressMeter
from automat.game.rom import MOVE_NAMES, SPECIES_LEN, SPECIES_NAMES, read_names
from automat.schema.events import GameEvent, make_event


class Mem(dict):
    def __missing__(self, key: int) -> int:
        return 0


def put(m: Mem, addr: int, data: list[int]) -> None:
    for i, b in enumerate(data):
        m[addr + i] = b


def add_mon(m: Mem, i: int, name: str, species: int, level: int, hp: int, max_hp: int, dvs: int):
    base = R.PARTY_MONS + i * R.PARTY_MON_SIZE
    m[R.PARTY_COUNT] = max(m[R.PARTY_COUNT], i + 1)
    m[base + R.O_SPECIES] = species
    put(m, base + R.O_HP, [hp >> 8, hp & 0xFF])
    put(m, base + R.O_MAX_HP, [max_hp >> 8, max_hp & 0xFF])
    m[base + R.O_LEVEL] = level
    put(m, base + R.O_MOVES, [1, 45, 0, 0])
    put(m, base + R.O_OT_ID, [0x12, 0x34])
    put(m, base + R.O_DVS, [dvs >> 8, dvs & 0xFF])
    put(m, R.PARTY_NICKS + i * R.NAME_LEN, encode(name))


def base_mem() -> Mem:
    m = Mem()
    m[R.MAP_ID], m[R.POS_X], m[R.POS_Y] = 1, 5, 7
    put(m, R.PLAYER_NAME, encode("RED"))
    put(m, R.MONEY, [0x00, 0x30, 0x00])  # BCD 3000
    add_mon(m, 0, "CHARMANDER", 0xB0, 8, 20, 25, 0xABCD)
    return m


def test_charmap_round_trip():
    assert decode(encode("PIKACHU used THUNDER!")) == "PIKACHU used THUNDER!"
    assert decode([0x80, 0x50, 0x81]) == "A"


def test_reads_party_and_place():
    s = read_state(base_mem(), step=3)
    assert (s.map_id, s.x, s.y, s.money, s.step) == (1, 5, 7, 3000, 3)
    (mon,) = s.party
    assert mon.name == "CHARMANDER" and mon.level == 8 and (mon.hp, mon.max_hp) == (20, 25)
    assert mon.slot == "mon:1234:abcd" and mon.moves == (1, 45)
    assert s.opponent is None and s.text == ""


def test_dialogue_box_needs_its_border():
    m = base_mem()
    row = R.TILE_MAP + (R.BOX_TOP + 2) * R.SCREEN_W + 1
    put(m, row, encode("Hello there!")[:-1])
    assert read_state(m).text == ""  # map tiles alone are not text
    m[R.TILE_MAP + R.BOX_TOP * R.SCREEN_W] = R.BOX_CORNER
    assert read_state(m).text == "Hello there!"


def test_events_between_states():
    m = base_mem()
    prev = read_state(m, 0)
    m[R.IS_IN_BATTLE], m[R.CUR_OPPONENT] = 2, 225
    put(m, R.ENEMY_NICK, encode("SQUIRTLE"))
    m[R.ENEMY_LEVEL] = 9
    mid = read_state(m, 1)
    kinds = [c.kind for c in diff(prev, mid)]
    assert kinds == ["battle_started"] and diff(prev, mid)[0].slot == "rival"
    assert mid.opponent is not None and mid.opponent.name == "SQUIRTLE"
    m[R.IS_IN_BATTLE] = 0
    base = R.PARTY_MONS
    m[base + R.O_LEVEL] = 9
    m[base + R.O_SPECIES] = 0xB2  # evolved, same DVs so same slot
    m[R.BADGES] = 0b1
    add_mon(m, 1, "PIDGEY", 0x24, 3, 0, 15, 0x1111)
    after = read_state(m, 2)
    kinds = {c.kind for c in diff(mid, after)}
    assert {"battle_ended", "level_up", "evolved", "badge", "joined_party"} <= kinds


def test_fainting_is_an_event():
    m = base_mem()
    prev = read_state(m)
    put(m, R.PARTY_MONS + R.O_HP, [0, 0])
    (c,) = diff(prev, read_state(m))
    assert c.kind == "fainted" and c.slot == "mon:1234:abcd"


def test_game_events_fit_the_schema():
    m = base_mem()
    prev = read_state(m)
    m[R.MAP_ID] = 12
    for c in diff(prev, read_state(m)):
        p = GameEvent(game="pokemon_red", step=1, kind=c.kind, slot=c.slot, value=c.value)
        assert make_event(p, t=1.0, source="test").type == "GameEvent"


def test_text_line():
    line = render(read_state(base_mem()))
    assert line.startswith("Viridian City (5,7). Party: CHARMANDER L8 20/25HP.")
    assert "Badges 0" in line


def test_rom_names_checked_against_first_entry():
    rom = bytearray(MOVE_NAMES + 100)
    rom[SPECIES_NAMES : SPECIES_NAMES + SPECIES_LEN] = bytes(encode("RHYDON") + [0x50] * 3)
    rom[MOVE_NAMES : MOVE_NAMES + 12] = bytes(encode("POUND") + encode("KARATE CHOP")[:6])
    names = read_names(bytes(rom))
    assert names.species_name(1) == "RHYDON" and names.move_name(1) == "POUND"
    assert read_names(bytes(len(rom))).species_name(1) == "species 1"


def test_learning_progress_pays_falling_error_not_noise():
    rng = np.random.default_rng(0)
    falling = np.linspace(2, 0, 400)
    noise = rng.normal(1, 0.5, 400)
    w = 50
    assert np.nanmean(learning_progress(falling, w)) > 0.2
    assert abs(np.nanmean(learning_progress(noise, w))) < 0.05
    meter = ProgressMeter(window=w)
    vals = [meter.update("mon:a", float(e)) for e in falling]
    assert vals[0] is None and vals[-1] is not None and vals[-1] > 0


def test_party_sheets_and_favourite():
    m = base_mem()
    sheets = PartySheets()
    prev = read_state(m)
    sheets.observe(prev, [])
    put(m, R.PARTY_MONS + R.O_HP, [0, 0])
    cur = read_state(m)
    sheets.observe(cur, diff(prev, cur))
    sheets.credit("mon:1234:abcd", surprise=2.0, progress=0.5)
    sheets.attach_episode("ep1", ["mon:1234:abcd"])
    sh = sheets.sheets["mon:1234:abcd"]
    assert sh.faints == 1 and sh.episodes == ["ep1"]
    assert sheets.favourite() == "mon:1234:abcd"
    assert "fainted 1x" in sheets.render()


def test_stuck_watch_fires_once():
    s = read_state(base_mem())
    watch = StuckWatch(window=10, max_distinct=2)
    flags = [watch.update(s) for _ in range(30)]
    assert sum(f is not None for f in flags) == 1


def test_random_walker_probabilities():
    p = BiasedRandom(seed=1).probabilities(read_state(base_mem()))
    assert abs(sum(p.values()) - 1) < 1e-9 and "start" not in p


def test_intro_is_not_pallet_town():
    m = Mem()  # no player name yet: the title screen and Oak's intro
    intro = read_state(m)
    assert not intro.started and render(intro) == "Intro, no game yet."
    assert diff(intro, intro) == []
    started = read_state(base_mem())
    (c,) = diff(intro, started)
    assert c.kind == "game_started" and c.value == 1


def test_text_counts_once_it_stops_typing():
    from automat.game.record import TextSettler

    m = base_mem()
    m[R.TILE_MAP + R.BOX_TOP * R.SCREEN_W] = R.BOX_CORNER
    row = R.TILE_MAP + (R.BOX_TOP + 2) * R.SCREEN_W + 1
    settle = TextSettler()
    seen = []
    for text in ["Hell", "Hello there!", "Hello there!", "Hello there!"]:
        put(m, row, encode(text.ljust(18))[:-1])
        seen.append(settle.settle(read_state(m)).text)
    assert seen == ["", "", "Hello there!", "Hello there!"]


def test_intro_lasts_until_the_player_walks():
    from automat.game.record import IntroLatch

    latch = IntroLatch()
    m = base_mem()  # name set and map 1 ...
    m[R.PARTY_COUNT] = 0  # ... but no party yet: could still be Oak talking
    assert not latch(read_state(m)).started
    m[R.TILE_MAP + R.BOX_TOP * R.SCREEN_W] = R.BOX_CORNER
    put(m, R.TILE_MAP + (R.BOX_TOP + 2) * R.SCREEN_W + 1, encode("Let's go!")[:-1])
    m[R.POS_X] = 6  # moved while dialogue shows: still a cutscene
    assert not latch(read_state(m)).started
    m[R.TILE_MAP + R.BOX_TOP * R.SCREEN_W] = 0
    m[R.POS_X] = 7
    assert latch(read_state(m)).started
    assert IntroLatch()(read_state(base_mem())).started  # a party means a game in progress


def test_battle_start_waits_for_the_opponent_data():
    m = base_mem()
    prev = read_state(m)
    m[R.IS_IN_BATTLE], m[R.CUR_OPPONENT] = 2, 225  # flag set, opponent not loaded yet
    loading = read_state(m)
    assert diff(prev, loading) == []
    m[R.ENEMY_LEVEL], m[R.ENEMY_SPECIES] = 5, 0xB0
    (c,) = diff(loading, read_state(m))
    assert c.kind == "battle_started" and c.detail["level"] == 5
