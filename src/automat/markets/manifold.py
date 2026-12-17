"""Pull resolved binary markets and their bets from Manifold's public API (no key, no account).

Everything is cached on disk, so a second run costs no requests. Manifold asks for at most
500 requests a minute; we stay far below that.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

API = "https://api.manifold.markets/v0"
UA = "automat-research-paper-trading/0.1"


def _get(path: str, params: dict[str, Any], pause: float = 0.15, tries: int = 5) -> Any:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
            time.sleep(pause)
            return out
        except Exception:  # noqa: BLE001 - network: back off and retry
            if i == tries - 1:
                raise
            time.sleep(2.0 * 2**i)
    raise RuntimeError("unreachable")


MARKET_KEYS = (
    "id",
    "question",
    "slug",
    "creatorId",
    "createdTime",
    "closeTime",
    "resolutionTime",
    "resolution",
    "uniqueBettorCount",
    "volume",
    "mechanism",
    "groupSlugs",
)


def fetch_markets(out: Path, since_ms: int, min_bettors: int = 15, page: int = 1000) -> list[dict]:
    """Resolved YES/NO binary markets created since `since_ms`, newest first.

    Search allows offset <= 1000, so we page by creation time with `beforeTime`."""
    if out.exists():
        return [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    keep: list[dict] = []
    before: int | None = None
    while True:
        params: dict[str, Any] = {
            "term": "",
            "filter": "resolved",
            "contractType": "BINARY",
            "sort": "newest",
            "limit": page,
        }
        if before:
            params["beforeTime"] = before
        batch = _get("search-markets", params)
        if not batch:
            break
        for m in batch:
            if (
                m.get("resolution") in ("YES", "NO")
                and m.get("uniqueBettorCount", 0) >= min_bettors
                and m.get("mechanism") == "cpmm-1"
                and m.get("token", "MANA") == "MANA"
            ):
                keep.append({k: m.get(k) for k in MARKET_KEYS})
        oldest = min(m["createdTime"] for m in batch)
        day = time.strftime("%Y-%m-%d", time.gmtime(oldest / 1000))
        print(f"markets: kept {len(keep)}, created back to {day}", flush=True)
        if oldest < since_ms or len(batch) < page or oldest == before:
            break
        before = oldest
    keep = [m for m in keep if m["createdTime"] >= since_ms]
    keep = list({m["id"]: m for m in keep}.values())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(m) + "\n" for m in keep), encoding="utf-8")
    return keep


BET_KEYS = (
    "userId",
    "createdTime",
    "outcome",
    "amount",
    "shares",
    "probBefore",
    "probAfter",
    "isRedemption",
    "isCancelled",
    "limitProb",
    "isFilled",
)


def fetch_bets(market_id: str, cache: Path, max_bets: int = 6000) -> list[dict]:
    """All bets on one market, oldest first (capped at `max_bets`)."""
    f = cache / f"{market_id}.json.gz"
    if f.exists():
        return json.loads(gzip.decompress(f.read_bytes()))
    bets: list[dict] = []
    before: str | None = None
    while len(bets) < max_bets:
        params: dict[str, Any] = {"contractId": market_id, "limit": 1000}
        if before:
            params["before"] = before
        batch = _get("bets", params)
        if not batch:
            break
        bets.extend({k: b.get(k) for k in BET_KEYS} for b in batch)
        before = batch[-1]["id"]
        if len(batch) < 1000:
            break
    bets.sort(key=lambda b: b["createdTime"])
    cache.mkdir(parents=True, exist_ok=True)
    f.write_bytes(gzip.compress(json.dumps(bets).encode()))
    return bets


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/markets/manifold")
    ap.add_argument("--since", default="2025-12-01")
    ap.add_argument("--min-bettors", type=int, default=15)
    a = ap.parse_args()
    root = Path(a.data)
    since = int(time.mktime(time.strptime(a.since, "%Y-%m-%d")) * 1000)
    ms = fetch_markets(root / "markets.jsonl", since, a.min_bettors)
    print(f"{len(ms)} markets; fetching bets", flush=True)
    from concurrent.futures import ThreadPoolExecutor

    # Four at a time keeps us near 4 requests a second, well under Manifold's 500 a minute.
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(lambda m: fetch_bets(m["id"], root / "bets"), ms)):
            if i % 200 == 0:
                print(f"bets {i}/{len(ms)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
