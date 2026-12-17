# Paper trading prediction markets with the trust gate

Status: first run, December 2026. No account, no money, no live trading. Every trade is on paper,
against resolved markets pulled from Manifold's free public API.

**Result: no edge.** Listening to the traders whose past claims checked out did not beat the
market price out of sample. Every strategy's log loss sits within about 0.01 bits per market of the
market's own, the 95% intervals cover zero or point the wrong way, and the paper profits are
noise. That is what was expected: a market is already a trust-weighted vote of its traders, paid
for in money. What the run does show is that the gate's machinery works on real data. Exploring
finds more good traders than the dark room does, PageRank re-probes dropped traders, and the
ledger says in plain words why each trader is kept or dropped.

Runs are deterministic: the same data gives the same numbers.

```bash
uv run automat markets fetch --since 2025-06-01   # ~4,800 markets and their bets, ~15 min, free
uv run automat markets backtest --frac 0.5        # writes runs/markets/<time>/
```

## The setup

**Partners are traders.** On Manifold every bet is public, with who placed it and the price before
and after. A trader's *claim* in a market is their net position (YES or NO) at the decision time.
Their claim *checks out* in bits: the sum over their bets of `log2 P_after(outcome) − log2
P_before(outcome)`, which is how far their trading moved the price toward what happened. That is
the "bits saved" of the gate rule in `docs/swarm.md`, measured against the market instead of
against nothing.

**The gate** (`src/automat/markets/gate.py`):

- **Attention budget.** The router follows at most 300 traders at a time. Only the claims of
  followed traders are heard, and only heard claims enter the ledger, so whom it follows decides
  what it can learn (bandit feedback, as with a paid API call).
- **Keep rule.** Keep a trader while the lower bound of their bits per market (mean − 1 standard
  error, after at least 3 checked markets) is above a floor of 0. Kept traders vote, weighted by
  their mean bits shrunk toward zero.
- **Exploration budget.** 20% of seats are always spent on probing traders with no record, or
  re-probing dropped ones. A dropped trader keeps its row and can rejoin.
- **PageRank discovery.** A graph of who traded the same way first ("B took YES before A did")
  is built from public bets only, never from outcomes. Half the probes go to the top of a
  PageRank personalised on the kept traders: traders whom trusted traders tend to follow.
- **Ledger.** Every status change is logged with its reason, e.g. *"kept: 205 checked markets,
  +0.423 bits each, lower bound +0.366 > floor, 143/205 on the winning side"* or *"dropped: 430
  checked markets, −0.023 bits each, lower bound −0.043 <= floor"*.

**Prediction.** At decision time, `logit p = logit(market price) + β × signal`, where the signal is
the trust-weighted net side of kept traders who hold a position. β is the only fitted number.

**Strictly out of sample.**

- Markets are ordered by decision time, a fixed fraction of the way through each market's life.
- At each decision the gate has seen only bets placed before it, and only outcomes of markets that
  had already resolved.
- β is fit on the first 60% of markets and frozen for the last 40%.
- The ledger keeps learning during the test period from markets that resolve, as a live trader's
  would.

**Paper trades.** Stake 1 unit at the decision-time price when the model and the price differ by
more than 3 points. There is no slippage and no fee. On a real automated market maker even a small
stake moves the price, so these numbers flatter every strategy a little.

**Data.** Manifold binary markets created from June 2025 that had resolved YES or NO by 13 December
2026, with at least 15 bettors and 10 bets before the decision time. That is 4,404 markets and
11,925 traders at the main setting. Manifold trades play money (mana), which matters: see the
caveats.

## Results

Main setting: decide halfway through each market. Train covers decisions from 3 Jun 2025 to 13 Apr
2026 (2,642 markets). Test covers 13 Apr to 12 Dec 2026 (1,762 markets).

| Strategy | Log loss (bits) | vs market [95% CI] | Accuracy | Paper trades | ROI [95% CI] |
| --- | --- | --- | --- | --- | --- |
| Market price | 0.761 | 0 | 0.726 | – | – |
| Base rate | 0.998 | +0.237 [+0.201, +0.270] | 0.551 | – | – |
| **Trust gate** | 0.760 | −0.0004 [−0.0038, +0.0029] | 0.726 | 214 | +1.0% [−12.3, +14.9] |
| Dark room (no exploring) | 0.763 | +0.0023 [−0.0009, +0.0056] | 0.726 | 231 | +1.4% [−13.6, +17.1] |
| Gate, random probes only | 0.764 | +0.0033 [−0.0005, +0.0073] | 0.727 | 272 | −4.3% [−15.9, +8.9] |
| Hear everyone (no attention limit) | 0.760 | −0.0005 [−0.0035, +0.0025] | 0.727 | 177 | +6.3% [−6.3, +18.7] |
| Follow all traders equally | 0.762 | +0.0014 [−0.0003, +0.0032] | 0.722 | 8 | – |
| Always-favorite (bet every market) | – | – | 0.726 | 1,762 | −1.3% [−4.3, +1.8] |

The same test with the decision a quarter or three quarters of the way through each market:

| Decide at | Test markets | Gate vs market (bits) | Dark room vs market | Hear everyone vs market | Always-favorite ROI |
| --- | --- | --- | --- | --- | --- |
| 25% | 1,599 | **+0.0082 [+0.0023, +0.0144]** (worse) | +0.0121 [+0.0066, +0.0179] (worse) | +0.0057 [−0.0003, +0.0120] | −5.7% [−9.2, −2.5] |
| 50% | 1,762 | −0.0004 [−0.0038, +0.0029] | +0.0023 [−0.0009, +0.0056] | −0.0005 [−0.0035, +0.0025] | −1.3% [−4.3, +1.8] |
| 75% | 1,854 | −0.0008 [−0.0026, +0.0012] | −0.0002 [−0.0015, +0.0011] | −0.0011 [−0.0035, +0.0013] | +0.5% [−2.1, +3.1] |

Early in a market's life the gate is significantly *worse* than the price. β, fit on the training
period, leaned on the signal harder than the test period rewarded. That is a small, honest case of
overfitting. The gate's 75% paper ROI of +26% on 57 trades has an interval of [−3%, +55%]. It is one
of about 15 comparisons in these tables, so it is not a finding.

The Manifold price was well calibrated on the test period. Every 10-point bin's YES rate was within
3 points of its mean price, except 0.8 to 0.9 (mean price 0.85, YES rate 0.78, n = 134).

## What the gate did learn

The gate machinery behaved the way the swarm design says it should, even though it found no
trading edge:

| At the end (decide at 50%) | Traders judged | Kept | Dropped | Status changes |
| --- | --- | --- | --- | --- |
| Trust gate (20% exploring, half via PageRank) | 396 | 84 | 316 | 1,349 |
| Gate, random probes only | 381 | 63 | 321 | 1,208 |
| Dark room (one look, never explores again) | 254 | 38 | 216 | 668 |

- **Exploring finds partners.** With the same 300 seats, the exploring gate judged 56% more
  traders and ended up keeping more than twice as many as the dark room (84 against 38; at 25% and
  75% it was 82 against 57 and 65 against 33). The dark
  room's set only shrinks.
- **PageRank probes may be better probes; the evidence is weak.** For the same number of probes,
  PageRank-guided exploring kept 84 traders against 63 for random probing at 50%, 65 against 55 at
  75%, and 82 against 82 at 25%. That is one seed per setting, so treat it as a lead, not a result. It also re-probes dropped traders whom trusted
  ones follow; the ledger shows one trader being dropped, re-probed through PageRank, and dropped
  again on more evidence.
- **Real skill exists and is measurable.** The top kept trader added +0.42 bits per market over
  205 checked markets (lower bound +0.37), on the winning side 70% of the time.

## Why there is no edge, and what that says

The traders the gate trusts are already trading, and their trades are what moved the price. By
the decision time their information is mostly in it. The gate scores their *whole* trading in a
market, much of which happens after the decision time, so it finds people who are good at moving
the price. Copying where they stand once they have moved it is worth little. As the author put it,
the market already does this: the money is the trust weighting. The test confirms the ledger bound
from the Lean work in a concrete case: routing between sources rearranges what they know, and
only new checks add to it. Here the sources' knowledge was mostly priced in already.

## Caveats

- **Play money.** Manifold uses mana, so stakes and incentives are lower than on real-money venues.
  A larger edge here than on Polymarket or Kalshi would be plausible, and even here none was found.
- **One venue, one seed.** Different exploration seeds and capacities were not swept.
- **Market selection.** Only markets that had already resolved were pulled, so the recent months
  over-represent short-lived markets.
- **No slippage.** Paper trades fill at the displayed price.

## Next tests, if worth doing

1. **Lead time instead of position.** Trust traders by how early they move toward the truth, and
   test the signal right after a trusted trader bets, before others follow. That is the only place
   copying could still pay, and it is closer to a latency race than to research.
2. **Across venues.** Treat Manifold, Polymarket, Kalshi and Metaculus as partners on the same
   questions, and gate on which venue's price checks out per topic. The hosts for Polymarket and
   Kalshi are already allowed in this environment. Matching the same question across venues is
   the hard part.
3. **Models as partners.** Swap traders for LLM forecasts (the swarm's nodes) on post-cutoff
   markets, priced per call. The same gate, ledger and baselines apply unchanged, and this is
   the direct test of the swarm design. It costs API money, so it needs a budget first.
