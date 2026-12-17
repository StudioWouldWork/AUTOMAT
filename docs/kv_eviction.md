# Keep-or-drop as KV cache eviction

The KV cache is the model's working memory. Today it keeps every token until the window is full,
then drops the oldest. The keep-or-drop law says a memory should stay only while it pays for its
upkeep. This experiment asks whether that rule, applied slot by slot to the cache, beats recency and
an attention-score method at the same cache size.

Each claim below is tagged:

- **proved**: follows from a Lean theorem or from arithmetic,
- **measured**: a number from the runs here, with its spread,
- **design**: a choice or a sketch, not tested.

## Set-up

- **Model** (measured on): Qwen3-0.6B (bf16 checkpoint, run in fp32 on CPU, eager attention),
  the small sibling of the Qwen3-8B backbone MiniCPM-o uses. The weights came from Docker Hub's
  `ai/qwen3:0.6b-safetensors` model artifact through Google's mirror, because the cloud session
  could not reach Hugging Face. The code takes any Qwen3 checkpoint in Hugging Face layout.
- **Texts**: 8 documents, the first 2048 tokens of each. Four are Gutenberg novels from
  `nltk_data` (Emma, Moby-Dick, The Man Who Was Thursday, Alice), cut a fifth of the way in. Four
  are the NFRD story transcripts (Pieman, Eye Spy, Oregon Trail, Baseball). Pieman is 1184 tokens.
- **Streaming**: the model reads each text in 32-token chunks. After each chunk every layer's
  cache is cut back to a budget of 128, 256 or 512 token slots (out of up to 2048). Cached keys
  keep their original rotary positions. New tokens get their true positions.
- **Policies** (design, `automat.bench.kv_evict`). Every policy keeps the first 4 tokens
  (attention sinks). Every policy except `recent` also keeps the newest half of the remaining
  slots. They differ only in how they fill the other half:

  | Policy | Fills the other half with | What it stands for |
  | --- | --- | --- |
  | `recent` | (no other half: all newest) | StreamingLLM, today's sliding window |
  | `random` | a random choice | the floor any score must beat |
  | `h2o` | the most attention received so far, per layer | H2O heavy hitters |
  | `surprise` | the tokens that were most surprising when read | surprise per byte |
  | `ledger` | the mean of the surprise rank and the recent-use rank | keep-or-drop |

  Every token costs the same bytes of cache (proved: 28 layers × 8 KV heads × 128 dims × 2 for
  K and V × 2 bytes = 112 KiB per token for Qwen3-0.6B in bf16, 144 KiB for Qwen3-8B with 36
  layers). So *surprise per byte ranks exactly like surprise per token*.

  Surprise is the token's bits, −log2 p, as the model read it under the cache it had at that
  moment. No policy sees the future. Recent use is the attention each slot received, summed over
  heads and queries, decayed by 0.9 per chunk. So `ledger` lets a surprising token in with credit,
  then drops it if nothing reads it again, and keeps a plain token that keeps being read.

- **Measures**:
  - bits per token on every token after the cache first fills (position ≥ budget + 32, where the
    policies start to differ);
  - bits on **long-range repeats**: tokens of 4 or more characters whose last earlier copy is more
    than a budget back. These are the tokens an old memory could help predict;
  - **passkey**: a sentence "the code for the blue locker is 4 8 1 7" placed at 10%, 40% or 70%
    of a 2048-token text, and a question at the end. 12 trials, scored teacher-forced on the four
    digits;
  - **Pieman event boundaries**: the 25 consensus boundaries from 205 people (Michelmann et al.
    2021, run 2, `consensus_boundaries`). For each token: how long a policy kept it, as a share of
    the rest of the story. Tokens within 3 s of a boundary against the rest, with 2000 circular
    shifts of the boundaries as the null.

Confidence intervals are 95% bootstraps over the 8 documents, of the paired difference from
`recent`.

## Results

### Perplexity (measured)

Bits per token, mean of 8 documents (lower is better):

| Budget | Policy | Bits/token | vs recent [95% CI] | Docs better | Long-range repeats | vs recent [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | full cache | 4.943 | | | 5.722 | |
| 128 | recent | 5.220 | | | 6.742 | |
| 128 | random | 5.193 | −0.027 [−0.035, −0.019] | 8/8 | 6.581 | −0.16 [−0.20, −0.13] |
| 128 | h2o | 5.179 | −0.041 [−0.090, +0.009] | 6/8 | 6.321 | −0.42 [−0.51, −0.32] |
| 128 | surprise | 5.140 | −0.081 [−0.108, −0.053] | 8/8 | 6.355 | −0.39 [−0.47, −0.30] |
| 128 | **ledger** | **5.065** | **−0.155 [−0.187, −0.125]** | 8/8 | **6.098** | **−0.64 [−0.76, −0.52]** |
| 256 | full cache | 4.934 | | | 5.917 | |
| 256 | recent | 5.095 | | | 6.755 | |
| 256 | random | 5.065 | −0.030 [−0.042, −0.017] | 7/8 | 6.585 | −0.17 [−0.23, −0.11] |
| 256 | h2o | 5.031 | −0.064 [−0.088, −0.041] | 8/8 | 6.260 | −0.50 [−0.65, −0.35] |
| 256 | surprise | 5.003 | −0.091 [−0.119, −0.067] | 8/8 | 6.238 | −0.52 [−0.66, −0.37] |
| 256 | **ledger** | **4.976** | **−0.119 [−0.144, −0.098]** | 8/8 | **6.155** | **−0.60 [−0.78, −0.42]** |
| 512 | full cache | 4.924 | | | 6.069 | |
| 512 | recent | 5.007 | | | 6.823 | |
| 512 | random | 4.978 | −0.029 [−0.051, −0.009] | 7/8 | 6.574 | −0.25 [−0.39, −0.13] |
| 512 | h2o | 4.968 | −0.039 [−0.061, −0.016] | 6/8 | 6.203 | −0.62 [−0.83, −0.40] |
| 512 | **surprise** | **4.915** | **−0.091 [−0.116, −0.066]** | 8/8 | **6.164** | −0.66 [−0.90, −0.43] |
| 512 | ledger | 4.918 | −0.089 [−0.114, −0.064] | 8/8 | 6.184 | −0.64 [−0.91, −0.38] |

The full-cache row changes with the budget only because the scored tokens change (those after
budget + 32).

Share of the gap between `recent` and the full cache that each policy closes:

| Budget | random | h2o | surprise | ledger |
| --- | --- | --- | --- | --- |
| 128 | 10% | 15% | 29% | **56%** |
| 256 | 18% | 39% | 57% | **74%** |
| 512 | 35% | 47% | **111%** | 108% |

![bits per token against budget](figures/kv_eviction_bits.png)

What this says:

1. **Surprise beats both baselines at every budget** (measured). Against `recent` it wins on all
   8 documents at every budget. Against H2O it is lower at every budget; the paired difference
   is not tested separately, but the CIs against `recent` barely overlap at 128 and 512.
2. **The keep-or-drop ledger is the best rule when memory is tight** (measured). At 128 slots
   (6% of the text) it closes 56% of the gap to the full cache, about twice surprise alone and
   nearly four times H2O. Credit for surprise plus rent paid in use beats either signal alone.
   At 512 slots surprise alone catches up.
3. **At 512 slots, surprise and the ledger do slightly better than keeping everything** (measured,
   small: 4.915 and 4.918 against 4.924, 8 documents). Dropping tokens nothing needs takes
   distractors out of attention. This is one model and short texts. Treat it as a hint.
4. **Old memories pay where they should** (measured). On long-range repeats, every scored policy
   beats `recent` by 0.4 to 0.7 bits. These tokens fell out of the window, so only a kept copy can
   help. `random` gets only a quarter of that, so the gain comes from what was chosen, not from
   keeping old tokens at all.

What each rule keeps from Pieman at 128 slots, beyond the sinks and the window (observed, not
scored):

- `surprise`: names and rare words: *Bronx, Dean, architect, punk, Catholic, Latin, Pie…*
- `ledger`: names and story words that keep being read: *Sheila, Angela, photographer, Catholic,
  fled, crying, Pie, Man*
- `h2o`: mostly punctuation, *I*, and quote marks, plus a few content words (*journalism,
  reporter, editor, story*). Accumulated attention rewards attention-sink tokens and old tokens,
  which have been looked at by more queries.

### Passkey (measured: a negative result)

| Budget | Policy | All 4 digits right | Digits right | Answer bits |
| --- | --- | --- | --- | --- |
| full | full | 100% (12) | 100% | 0.1 |
| 128 | recent | 0% (12) | 8% | 14.7 |
| 128 | random | 0% (12) | 8% | 14.8 |
| 128 | h2o | 0% (12) | 10% | 14.6 |
| 128 | surprise | 0% (12) | 10% | 14.6 |
| 128 | ledger | 0% (12) | 12% | 14.5 |
| 256 | recent | 0% (12) | 10% | 14.8 |
| 256 | random | 0% (12) | 12% | 14.7 |
| 256 | h2o | 0% (12) | 12% | 14.4 |
| 256 | surprise | 0% (12) | 10% | 14.7 |
| 256 | ledger | 0% (12) | 10% | 14.6 |
| 512 | recent | 0% (12) | 10% | 14.8 |
| 512 | random | 0% (12) | 19% | 13.1 |
| 512 | h2o | 0% (12) | 15% | 13.6 |
| 512 | surprise | 0% (12) | 8% | 14.7 |
| 512 | ledger | 0% (12) | 10% | 14.6 |

With the full cache the model reads the code back in all 12 trials. Under every budget and every
policy it fails all 12, and gets about 10% of single digits right, which is chance. None of the
rules keeps four specific digit tokens alive across the 600 to 1,800 tokens between the code and
the question.
The digits are only about 3 bits each, mid-range for surprise, and once they are evicted no rule
can bring them back. Token-level eviction keeps a gist (names and rare words), not an exact
record. For exact recall the robot needs an episode store that can be read back, which is what
the tiering below is for.

### Pieman event boundaries (measured: no link)

| Measure | Budget | Near boundary minus elsewhere | p (circular shift) |
| --- | --- | --- | --- |
| surprise as read (bits) | full | -0.71 | 0.978 |
| recent: share of the rest of the story kept | 128 | -0.020 | 0.734 |
| random: share of the rest of the story kept | 128 | -0.014 | 0.677 |
| h2o: share of the rest of the story kept | 128 | -0.010 | 0.616 |
| surprise: share of the rest of the story kept | 128 | -0.030 | 0.879 |
| ledger: share of the rest of the story kept | 128 | -0.031 | 0.919 |
| recent: share of the rest of the story kept | 256 | +0.049 | 0.103 |
| random: share of the rest of the story kept | 256 | +0.038 | 0.061 |
| h2o: share of the rest of the story kept | 256 | +0.020 | 0.189 |
| surprise: share of the rest of the story kept | 256 | -0.025 | 0.801 |
| ledger: share of the rest of the story kept | 256 | +0.006 | 0.346 |
| recent: share of the rest of the story kept | 512 | -0.030 | 0.787 |
| random: share of the rest of the story kept | 512 | -0.008 | 0.676 |
| h2o: share of the rest of the story kept | 512 | +0.010 | 0.302 |
| surprise: share of the rest of the story kept | 512 | -0.030 | 0.865 |
| ledger: share of the rest of the story kept | 512 | -0.021 | 0.764 |

Tokens near the 25 human event boundaries are **less** surprising than the rest for this small
text model (−0.71 bits, p = 0.98 against shifted boundaries). No policy keeps tokens near
boundaries longer than chance. This fits `docs/segmentation.md`: text-token surprise cut at
chance there too (EM-LLM's rule), and only MiniCPM-o's listening "wants to talk" signal and its
audio found boundaries. So the eviction gain here is from **what** a token is (a name, a rare
word), not from **where** it sits in the story's events. Boundary-aware eviction would need the
omni model's surprise, not text surprise.

## How it ties to the theory

- **Keep-or-drop** (design → measured). The ledger is the law's direct reading: a memory enters
  with credit for what it taught (surprise) and stays while it keeps being used (attention
  received, decayed). It is the best rule at tight budgets here. This is a measured result for one
  0.6B model on 8 short texts, not a proof that the rule is optimal.
- **Calibration and the noise floor** (design). `random` is the noise floor: any rule must beat
  what blind keeping earns. All three scored rules clear it at every budget (measured).
- **Letting go has a cost** (measured). The scored rules give half the window away, so a bad
  score could do worse than plain recency. Surprise and the ledger never did (8/8 documents at
  every budget); H2O did on 2 of 8 documents at 128 and 512 slots.

## Later step: VRAM, RAM and SSD tiering (design, not built)

Dropped slots don't have to be deleted. On the local GPU box, the cache can be a ledger across three
tiers:

| Tier | Holds | Size on the box | Read cost for a 64-token episode of Qwen3-8B (9.4 MB) |
| --- | --- | --- | --- |
| Hot: VRAM | sinks, the recent window, the ledger's top slots | ~5 GB beside MiniCPM-o ≈ 35k tokens | already in attention |
| Warm: system RAM (pinned) | evicted slots, grouped into episodes at surprise cuts | ~16 GB ≈ 110k tokens | ~0.2–0.4 ms over PCIe 5.0 (estimate) |
| Cold: NVMe SSD | older episodes, compressed (8-bit K/V halves the bytes) | 100s of GB ≈ millions of tokens | ~1.5–3 ms at 3–7 GB/s plus seek (estimate) |

Byte sizes are arithmetic (proved: 144 KiB per token × tokens). Read times are estimates from
bus and drive specs, not measured.

Rules (design):

1. **Demote, don't delete.** When the ledger evicts a slot from VRAM it goes to RAM with its
   credit. RAM episodes that go unread for long enough go to SSD. Nothing is lost, so a wrong drop
   can be undone. That is what the passkey test lacked.
2. **Promote on prediction, through the trust gate.** Each turn, score warm episodes against the
   current query (e.g. mean of the query against each episode's mean key, as in EM-LLM and
   InfLLM). An episode comes back to VRAM only if loading it lowers surprise on the next chunk
   by more than its fetch cost, checked against the recall gauge in `docs/keep_policy.md`. If it
   doesn't pay, it goes back down.
3. **Episodes are the unit of transfer.** Moving single tokens costs a PCIe round trip each.
   Group evicted slots into episodes at surprise cuts (`episodes_emllm`) so one fetch brings back
   a whole event.
4. **One rule at every tier.** Credit = surprise at write + decayed use. VRAM keeps the top of
   the ledger, RAM the middle, SSD the tail. The same number decides every move.

The test for this step: the passkey task above, with evicted slots demoted to RAM instead of
deleted and promoted by query match. It should recover exact recall at the same VRAM budget.
Then the two-session carryover test (`docs/carryover.md`) with the session-A cache stored on the
SSD overnight.

## Limits

- One small model (0.6B) on CPU, 8 texts of up to 2048 tokens. The 8B model on the GPU box, and
  longer texts (32k+), are the next run. The code is unchanged for that apart from the device.
- The Qwen3 checkpoint is the post-trained hybrid model, not the base model.
- Same slots in every layer for `recent`, `random`, `surprise`; per-layer slots for `h2o` and
  `ledger`. Real H2O chooses per head; this version is per layer, so it may understate H2O.
- 12 passkey trials, 25 Pieman boundaries: small.
- Some Gutenberg text is surely in the model's training data. That affects all policies alike.

## Reproduce

```bash
uv sync --extra gpu
# data: nltk_data gutenberg.zip unzipped to DATA/gutenberg, and the NFRD github repo at DATA/nfrd
python scripts/kv_evict.py MODEL_DIR DATA OUT/ppl --tokens 2048 --skip-passkey
python scripts/kv_evict.py MODEL_DIR DATA OUT/pk  --tokens 2048 --skip-ppl
python scripts/kv_evict_report.py OUT/ppl OUT/pk DATA OUT/report MODEL_DIR
```

About 2 hours on 4 CPU cores for both halves. Results of this run are in
`docs/figures/kv_eviction_summary.json`.
