import importlib.util
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from automat.mixer import Mixer, MixerConfig, MixerRunConfig, Vote, run_mixer
from automat.mixer.mix import Expert, mix, surprise_of
from automat.mixer.models import OpenAICompatible, Simulated, build
from automat.mixer.run import PoolSpec
from automat.mixer.tasks import (
    CODING,
    coding_tasks,
    extract_code,
    grade,
    run_code,
    vision_tasks,
)

REF = Path(__file__).parent / "data" / "mixer" / "reference.py"


# -- ground truth ------------------------------------------------------------------------------


def test_reference_solutions_pass_every_coding_task():
    src = REF.read_text()
    for task in coding_tasks():
        key, ok = grade(task, f"```python\n{src}\n```")
        assert ok, (task.id, key)


def test_reference_module_matches_expected_outputs_in_process():
    spec = importlib.util.spec_from_file_location("mixer_reference", REF)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, _, _, tests in CODING:
        for args, want in tests:
            assert getattr(mod, name)(*json.loads(json.dumps(args))) == want, name


def test_wrong_broken_and_hanging_code_fail():
    task = next(t for t in coding_tasks() if t.func == "collatz")
    assert not grade(task, "def collatz(n):\n    return 0")[1]
    assert not grade(task, "def collatz(n:")[1]
    assert run_code("def f(x):\n    while True: pass", "f", [[1]], timeout=2) == ["error"]


def test_programs_that_behave_alike_share_a_key():
    task = next(t for t in coding_tasks() if t.func == "collatz")
    a = grade(task, "def collatz(n):\n    return 0")
    b = grade(task, "```python\ndef collatz(n):\n    x = 0\n    return x\n```")
    assert a == b


def test_extract_code_takes_the_fenced_block():
    assert extract_code("hi\n```python\nx = 1\n```\nbye") == "x = 1\n"


def test_vision_tasks_have_png_and_answers_that_match_the_text_view():
    for t in vision_tasks(30, seed=3):
        assert t.png is not None and t.png.startswith(b"\x89PNG")
        rows = [ln.replace(" ", "") for ln in t.prompt.splitlines()[1:] if ln and " " in ln]
        rows = [r for r in rows if set(r) <= set("RGB.")]
        q = t.prompt.splitlines()[-1]
        if "colored" in q:
            assert int(t.answer or -1) == sum(len(r) - r.count(".") for r in rows)
        elif "Which row" in q:
            col = {"red": "R", "green": "G", "blue": "B"}[q.split("most ")[1].split()[0]]
            counts = [r.count(col) for r in rows]
            assert counts.count(max(counts)) == 1
            assert int(t.answer or -1) == counts.index(max(counts)) + 1
        else:
            col = {"red": "R", "green": "G", "blue": "B"}[q.split("many ")[1].split()[0]]
            assert int(t.answer or -1) == sum(r.count(col) for r in rows)


# -- the mixer ---------------------------------------------------------------------------------


def test_mixture_with_one_model_gives_its_accuracy():
    p, _ = mix([Expert("a", 0.7, 1.0)], space=1000)
    assert p["a"] == pytest.approx(0.7)


def test_agreement_is_evidence():
    one = surprise_of([Expert("a", 0.6, 1.0)], [Vote("x", "a", True, 0)], 100)
    two = surprise_of(
        [Expert("a", 0.6, 1.0), Expert("a", 0.6, 1.0)],
        [Vote("x", "a", True, 0), Vote("y", "a", True, 0)],
        100,
    )
    assert two < one


def _feed(m: Mixer, n: int, good_cost=0.0, bad_cost=0.0, seed=0):
    import random

    rng = random.Random(seed)
    steps = []
    for i in range(n):
        good = rng.random() < 0.9
        bad = rng.random() < 0.2
        votes = [
            Vote("good", "t" if good else "g", good, good_cost, "k"),
            Vote("bad", "t" if bad else f"b{i % 3}", bad, bad_cost, "k"),
        ]
        names = [v.predictor for v in votes]
        steps.append(m.observe(f"t{i}", votes, 64, probed=[]))
        assert names
    return steps


def test_mixer_learns_whom_to_trust():
    m = Mixer(["good", "bad"], MixerConfig(min_calls=10**9))
    steps = _feed(m, 200)
    assert m.stats["good"].w > m.stats["bad"].w
    assert m.stats["good"].accuracy("k", 0.02) > 0.7 > m.stats["bad"].accuracy("k", 0.02)
    late = steps[100:]
    assert sum(s.surprise for s in late) < sum(s.surprise_naive for s in late)


def test_keep_or_drop_drops_a_model_whose_bits_cost_too_much_and_reprobes_it():
    cfg = MixerConfig(bits_per_usd=1000, min_calls=5, probe_every=5, seed=1)
    m = Mixer(["good", "bad"], cfg)
    _feed(m, 50, good_cost=0.0, bad_cost=0.01)  # 10 bits of price per call, saves ~0
    assert not m.stats["bad"].kept
    assert m.stats["good"].kept
    probes = 0
    for _ in range(200):
        kept, probed = m.plan(["good", "bad"])
        assert kept == ["good"]
        probes += probed == ["bad"]
    assert 20 < probes < 70  # about one in five


def test_pool_never_empties():
    cfg = MixerConfig(bits_per_usd=1e6, min_calls=1)
    m = Mixer(["a", "b"], cfg)
    for i in range(20):
        votes = [Vote(p, "x", True, 0.01, "k") for p in m.plan(["a", "b"])[0]]
        m.observe(f"t{i}", votes, 10, [])
    assert sum(st.kept for st in m.stats.values()) >= 1


def test_drifting_model_rejoins_after_reprobe():
    cfg = MixerConfig(bits_per_usd=0, floor_bits=0.3, min_calls=5, probe_every=3, seed=0)
    names = ["steady", "late"]
    m = Mixer(names, cfg)
    preds = {
        "steady": Simulated("steady", "text", {"vision": 0.5}),
        "late": Simulated("late", "text", {"vision": 0.0}, drift={150: {"vision": 0.95}}),
    }
    tasks = vision_tasks(60, seed=1) * 5
    for i, t in enumerate(tasks):
        kept, probed = m.plan(names)
        votes = []
        for n in kept + probed:
            preds[n].clock = i
            r = preds[n].ask(t)
            assert r.graded
            votes.append(Vote(n, r.graded[0], r.graded[1], 0.0, t.kind))
        m.observe(t.id, votes, t.space, probed)
    st = m.stats["late"]
    assert st.drops >= 1 and st.rejoins >= 1 and st.kept


# -- backends and the run ----------------------------------------------------------------------


def test_build_splits_views():
    ps = build({"backend": "simulated", "name": "v", "views": ["text", "image"], "skill": {}})
    assert [p.name for p in ps] == ["v@text", "v@image"]


class _Fake(BaseHTTPRequestHandler):
    seen: list[dict] = []
    status = 200

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append({"body": body, "auth": self.headers.get("Authorization")})
        if _Fake.status != 200:
            self.send_response(_Fake.status)
            self.end_headers()
            self.wfile.write(b"nope")
            return
        out = {
            "choices": [{"message": {"content": "The answer is 7"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 10},
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _Fake.seen.clear()
    _Fake.status = 200
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_sends_image_and_prices_tokens(fake_server, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "k")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    p = OpenAICompatible(
        name="m@image",
        model="m",
        view="image",
        base_url=fake_server,
        api_key_env="FAKE_KEY",
        usd_per_mtok_in=1.0,
        usd_per_mtok_out=2.0,
        shadow_usd_per_call=0.5,
        min_interval_s=0,
    )
    t = vision_tasks(1)[0]
    r = p.ask(t)
    assert r.error is None and r.text.endswith("7")
    assert r.cost_usd == pytest.approx((1000 * 1.0 + 10 * 2.0) / 1e6)
    assert r.shadow_usd == 0.5
    content = _Fake.seen[0]["body"]["messages"][0]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert _Fake.seen[0]["auth"] == "Bearer k"


def test_openai_compatible_reports_http_errors(fake_server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    _Fake.status = 400
    p = OpenAICompatible(
        name="m@text", model="m", base_url=fake_server, api_key_env=None, min_interval_s=0
    )
    r = p.ask(coding_tasks()[0])
    assert r.error and "HTTP 400" in r.error


def test_run_writes_a_run_folder(tmp_path):
    cfg = MixerRunConfig(
        name="t",
        models=[
            {"backend": "simulated", "name": "a", "skill": {"code": 0.8, "vision": 0.6}},
            {
                "backend": "simulated",
                "name": "v",
                "views": ["text", "image"],
                "skill": {"code": 0.3, "vision": 0.4, "vision@image": 0.9},
                "usd_per_call": {"vision@image": 0.001},
            },
        ],
        pools=[PoolSpec("all", ["*"]), PoolSpec("img", ["v@image"])],
        vision=6,
        runs_dir=tmp_path,
    )
    path = run_mixer(cfg)
    s = json.loads((path / "summary.json").read_text())
    assert s["tasks"] == len(CODING) + 6
    assert set(s["pools"]) == {"all", "img"}
    assert s["pools"]["img"]["by_kind"]["code"]["bits"] == 0
    assert math.isclose(s["real_spend_usd"], 6 * 0.001)
    for f in ("summary.md", "curves.png", "steps.all.jsonl", "replies.jsonl", "config.yaml"):
        assert (path / f).exists()
