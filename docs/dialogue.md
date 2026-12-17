# Two models talk until they settle

Two different open chat models talk to each other with no person in the loop. Every message is
scored by the model that hears it: bits per token of the message, given everything that listener
has seen. That is each partner's surprise at the other, turn by turn, which is the quantity
sections 16, 23 and 24 of `lean/AutomatGeneral.lean` make predictions about:

- Coupling alone freezes (section 23): two learners that only pass surprise back and forth should
  drain it and come to rest.
- A group freezes when the gain is below 1, and an endless conversation needs a gain of at least 1
  (section 24).
- The flip (section 16): a pressure counter that fires when things go stale keeps the pair moving.

Open weights are the point: an API model gives text, but not the probabilities that surprise
needs.

## Run it

On the local GPU box (setup in `docs/gpu.md`):

```bash
uv sync --extra gpu
uv run automat dialogue run --turns 60 --temperature 0 0.7 1.0 --flip-after 0 4 --seed 0 1
```

That is 12 conversations of 60 turns between Qwen3-1.7B (A, hears the opener) and
SmolLM2-1.7B-Instruct (B). Both fit on the card at once in bf16, about 7 GB together, and the
whole sweep takes a few minutes. Any two chat models work: `--a`, `--b`, and `--quantize 8bit` for
bigger ones. Each run is printed as it goes, one line per turn with the listener's surprise.

On a free Kaggle notebook (GPU T4 x2 or P100, internet on):

```python
!git clone <repository-url> automat_research && cd automat_research && pip install -q -e ".[gpu]"
!cd automat_research && automat dialogue run --dtype float16 --turns 60 --temperature 0 0.7 1.0 --flip-after 0 4 --seed 0 1
```

Kaggle's T4 and P100 have no bf16, hence `--dtype float16`.

## What comes out

`runs/dialogue/<time>-<a>-x-<b>/` holds one folder per conversation (`turns.jsonl`,
`transcript.md`, `verdict.json`, `surprise.png`) and `sweep.csv`, one row per conversation.
`automat dialogue analyse <folder>` re-reads a saved conversation.

The verdict names one regime, from the last third of the conversation:

| Regime | What it looks like | Theory |
| --- | --- | --- |
| `frozen-echo` | They say nearly the same thing to each other ("Thank you!" "Thank you too!") | Consensus rest point, Runaround |
| `frozen-loop` | Each repeats its own lines on a cycle; `period` is in turns | Dark room by repetition |
| `settled` | No copying, but surprise has fallen below half of where it started | Low-surprise rest point |
| `lively` | Surprise holds up and lines keep changing | Humming along, gain at least 1 |
| `diverging` | Surprise more than doubles, usually degenerate text | Outside the bounded-group theorems |

Also in the verdict: `froze_at` (the turn the final run of near-repeats began), the similarity of
each turn to the one `lag` turns back, head and tail surprise for each listener, the flips and how
many of them broke a freeze for at least 4 turns, and a gain fit. The fit regresses each round's
surprise on the previous round's, `x[r+1] = g x[r] + c`; with `g < 1` the curve heads to the
fixed point `c / (1 - g)`. A fixed point near zero is freezing, one well above zero is humming.
This `g` is a rough empirical stand-in for section 24's gain, not the same quantity: the theorem's
gain is surprise created per unit removed, and the fit only sees the net curve.

## Limits

- Neither model learns during the run. Their weights are fixed; the only memory is the context
  window (`--memory`, 16 messages each by default). So "learning" here is in-context, and a frozen
  pair is two fixed policies that found a fixed point, not two learners that stopped learning.
- Temperature is outside noise. At temperature 0 the whole run is deterministic and a freeze is
  forever once it starts; sampling can kick a pair out of a loop by chance. Compare the flip
  against no flip at the same temperature.
- Similarity is character trigrams, which catches copying but not two lines that say the same
  thing in different words.
- The flip note is text in the system prompt. It is triggered by the agent's own surprise and
  repeat counter, but what it does is whatever the model makes of the note.

## First results (2026-12-12, CPU, 12 conversations, 4 h 11 min)

Qwen3-1.7B (A) and SmolLM2-1.7B-Instruct (B), 60 turns, the default opener, 16 messages of
memory each.

| Temperature | No flip | Flip after 4 stale turns |
| --- | --- | --- |
| 0 | frozen-loop, period 4, from turn 14; surprise 0.001 bits/token | frozen-loop, period 4; 11 flips, 3 broke it briefly |
| 0.7 | frozen-loop, period 2, from turn 19 (seed 0) and 36 (seed 1) | frozen-loop from 23; frozen-echo from 43 (12 flips, none held) |
| 1.0 | lively at turn 60, both seeds; surprise settles near 1.5 to 1.7 | frozen-echo from 37 and 51 |

Seeds 0 and 1 are identical at temperature 0, as they should be. Surprise starts near 2.5 bits
per token (3.0 at temperature 1.0) in every run.

- **Coupling alone freezes.** Every fitted `g` is below 1 (0.64 to 0.91). Without outside noise
  the pair reaches a dark room within 14 to 36 turns: at temperature 0 two messages about the
  Doge's Palace alternate word for word from turn 48 on, each heard at 0.00 bits.
- **Noise, not novelty, keeps the lively runs up.** At temperature 1.0 the curve heads to a
  fixed point near 1.75 bits instead of zero, but the transcript is two models praising each
  other's "poetic vision of storytelling" in ever-new words. Surprise held up by sampling is the
  noisy TV, which the reward guardrails already refuse to pay for.
- **The flip as built fails, and at temperature 1.0 it makes things worse.** A "change the
  subject" note in the system prompt does not change the game: the model copies the context
  anyway, and the extra instruction pushes the pair into echoing each other. Section 16's flip
  changes what the agent is doing; this one only asks it to.
- **The rest point is agreement.** Most frozen runs open each message with "You're absolutely
  right" or "I completely agree". Instruction-tuned assistants are trained toward the
  sycophantic consensus that the theory calls a stuck equilibrium.

A GPU rerun of the same sweep is queued behind the MiniCPM talk1 run.
