import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "maxscore_gap", Path(__file__).parents[1] / "scripts" / "maxscore_gap.py"
)
assert spec and spec.loader
gap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gap)


def _write(run: Path, task: str, filt: str, hits: list[int]) -> None:
    d = run / "greedy" / "model"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"samples_{task}_2026-12-13T17-00-00.jsonl", "a") as f:
        for i, h in enumerate(hits):
            rec = {
                "doc_id": i,
                "filter": filt,
                "target": "#### 7",
                "filtered_resps": ["7" if h else "8"],
                "exact_match": float(h),
            }
            f.write(json.dumps(rec) + "\n")


def test_scores_gap_and_misses(tmp_path: Path) -> None:
    _write(tmp_path, "gsm8k_platinum_cot_zeroshot", "flexible-extract", [1, 1, 1, 0])
    out = gap.report(tmp_path, ceiling=1.0, show_misses=10)
    assert "| gsm8k_platinum_cot_zeroshot | flexible-extract | 4 | 75.0% |" in out
    assert "+25.0%" in out
    assert "doc 3" in out and "doc 0" not in out


def test_wilson_interval_brackets_the_rate() -> None:
    lo, hi = gap.wilson(95, 100)
    assert lo < 0.95 < hi and hi <= 1.0
    assert gap.wilson(0, 0) == (0.0, 0.0)


def test_joules_integrates_power_between_marks(tmp_path: Path) -> None:
    from datetime import datetime

    t0 = datetime(2026, 12, 13, 17, 0, 0).timestamp()
    (tmp_path / "t0_greedy").write_text(str(t0))
    (tmp_path / "t0_maj8").write_text(str(t0 + 10))
    (tmp_path / "t_end").write_text(str(t0 + 30))
    rows = [
        datetime.fromtimestamp(t0 + s).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3] + ", 200.00"
        for s in range(31)
    ]
    (tmp_path / "power.csv").write_text("\n".join(rows))
    e = gap.joules(tmp_path)
    assert abs(e["greedy"] - 2000) < 1e-6 and abs(e["maj8"] - 4000) < 1e-6
