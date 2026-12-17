# Learning from many model APIs at once

`automat mixer` treats a pool of cheap or open-weight model APIs, plus MiniCPM-o on your own GPU,
as predictors in one context mixer. Every answer is scored against truth from outside the models
(tests that pass, a count that is right), each model is weighted by its recent surprise, and the
keep-or-drop rule decides which models are worth calling at all.

```bash
uv run automat mixer run --config configs/mixer.sim.yaml    # offline, simulated models, $0
export OPENROUTER_API_KEY=...                               # free account, never in git
uv run automat mixer run --config configs/mixer.free.yaml   # free models + local MiniCPM-o, $0
uv run automat mixer run --config configs/mixer.cheap.yaml  # adds two paid models, capped at $0.25
```

Each run writes a folder under `runs_dir` with `summary.md`, `summary.json`, `curves.png` (bits per
dollar, and the learning curve), every reply in `replies.jsonl`, and each pool's steps.

## How it applies the learning law

| Law (GENERALISED.md) | Here |
| --- | --- |
| Surprise is `-log2 P(truth)` | The mixer's surprise on a task, with the truth from tests or from the picture we drew. Before anyone answers it is `log2(answer space)`: 16 bits for code (a modelling choice), 2 to 6 bits for a grid question. |
| Learning is surprise going down | **Bits gained** = prior − surprise, summed over tasks: what the pool told us. **Bits learned** = surprise with nothing learned (equal weights, every model a coin flip) − surprise with what the mixer has learned. |
| Weight by recent surprise | PAQ-style logistic mixing, lifted from bits to answers: `P(a) ∝ Π q_i(a)^w_i`. Each model's accuracy per task kind is a faded count (it tracks the recent past), and each weight takes a gradient step on the mixer's log loss after every task. Agreeing models count as evidence, and the weights learn how much two models overlap. |
| Keep-or-drop: `n × saved > upkeep + floor` | Per call: keep a model while the bits it saves the mixer (surprise without it − surprise with it) beat `bits_per_usd × cost + floor_bits`. At most one model is dropped per task, so a group of redundant models thins out instead of vanishing at once. |
| Never delete structure | A dropped model keeps its weight and counts. It is re-probed about once every `probe_every` tasks, and rejoins as soon as it pays again (tested with a model that gets better halfway through). |
| The price picks the Pareto point | `bits_per_usd` is the price. Sweep it to trace bits against dollars; the sim config runs two prices side by side. |

A free call is not free: it spends 1 of 50 daily requests. `shadow_usd_per_call` prices that for
the budget rule. Shadow prices never count as spend, and the spend cap only sees real dollars.

## Ground truth

- **Code (20 tasks).** Small functions with hidden tests (Roman numerals, edit distance,
  topological order, ISBN check and so on). Reference answers in `tests/data/mixer/reference.py`
  are checked in CI, so every expected output is right. Programs are keyed by what they return on
  the test inputs, so two programs that behave the same vote for the same answer.
- **Vision (any number, from a seed).** Coloured grids drawn here, with counting and comparison
  questions. Each comes as a PNG for vision-language models and as an ASCII grid for text-only
  ones: the same question in two views.

Model-written code runs in a separate Python process with time and memory limits, an empty folder
and an empty environment. That stops accidents, not attacks. Run live benches in a container or VM.

## Does multimodal learn faster?

This is what the `text-only` and `sees-images` pools measure, rather than assume. They see the
same vision tasks; one reads the grid as text, the other sees the picture, and the summary gives
bits per dollar, bits per call and accuracy for each. Replies are shared between pools, so the
comparison costs nothing extra.

What to expect, and why it might go either way:

- **Per example, a picture can carry more.** When the information is visual, a text-only model
  only sees what someone wrote down. For a robot, its own camera is the multimodal teacher that
  matters most, and the world's answers are free.
- **Per dollar, a picture costs more.** One image is a few hundred to about 1,500 input tokens,
  against about 150 for the question as text. Bits per dollar can fall even when bits per call rise.
- **This test favours text.** A grid written out exactly is easier to count than one seen. Photos
  have no exact text view at all, so this bench understates what vision is for. Treat a win for
  images here as strong evidence and a loss as weak evidence.

The simulated run only shows that the measurement works: its skills and prices are made up.
The real answer is the `sees-images` row of a live run.

## What it costs

| Setup | Real spend | Limits |
| --- | --- | --- |
| `mixer.sim.yaml` | $0 | none |
| `mixer.free.yaml` (OpenRouter free models) | $0 | 20 requests a minute, **50 a day**. About 90 calls per full run, so it takes two days; the reply cache makes day two continue, not repeat. |
| OpenRouter with $10 of credit bought once | $0 per call for free models | 1,000 free requests a day. Free calls don't use the credit; it only unlocks the higher limit. |
| `mixer.cheap.yaml` (adds Mistral Small 4, Llama 4 Maverick) | about $0.05 per full run | Capped by `max_usd` (default $0.25). Prices late 2026: Mistral Small 4 $0.15 / $0.60, Llama 4 Maverick $0.19 / $0.65 per million tokens in / out. OpenRouter reports each call's real cost, which is what is recorded. |
| MiniCPM-o 4.5 on the local GPU | electricity: about $0.06 an hour at 400 W and $0.15/kWh | None. Needs `uv sync --extra gpu`. The chat backend is written against the model's `chat()` API and is not yet run on the GPU. |

Free model ids change often; check the [free models list](https://openrouter.ai/collections/free-models)
before a run and edit `model` in the config.

## Provider terms

Only open-weight models are configured. Using their *answers* inside the mixer (scoring, weighting,
picking) is allowed by every license below. Training a model on their outputs is where terms differ:

| Model family | License | Training another model on its outputs |
| --- | --- | --- |
| Qwen (most open releases) | Apache 2.0 | Allowed |
| Gemma 4 | Apache 2.0 | Allowed |
| Gemma 3 and earlier | Gemma Terms of Use | Allowed, but the trained model counts as a Gemma "Model Derivative" and carries Gemma's terms and use policy |
| Llama 3.1 and later, Llama 4 | Llama Community License | Allowed; a distributed model trained on Llama outputs must put "Llama" at the start of its name, and the acceptable use policy applies |
| Mistral open-weight releases | Mostly Apache 2.0 (check each model card) | Allowed under Apache 2.0 |
| NVIDIA Nemotron | NVIDIA Open Model License | Allowed (check the card for each model) |
| Closed APIs (OpenAI, Anthropic, Google Gemini) | Provider terms | Forbidden for building competing models. Not used here. |

Free providers on OpenRouter may log prompts and train on them. Send only these synthetic tasks,
never anything personal.

## Is distilling everyone still distillation?

Yes. Learning from many teachers is still distillation; the literature calls it multi-teacher or
ensemble distillation. Mixing many teachers dilutes any one model's fingerprint, but it doesn't
change what is happening: you are learning from their outputs. So the licenses above still apply
model by model.

What this prototype does is narrower than distillation. It keeps a few numbers per model (a
weight, an accuracy per task kind, a price) and keeps only answers that outside truth confirmed.
The bits it keeps come from the tests and the pictures, not from the models; the models only
propose. That is closer to scoring contractors than to copying any of them, and it is the cleanest
position available: use models as proposal generators and let the world grade them.

Did those models pay for their data? Mostly not, for the bulk of it. Nearly every large model,
open or closed, was pretrained on scraped web text whose authors were not asked or paid; the
companies argue fair use and the courts have not settled it. Some data was plainly taken: in 2025
Anthropic, which makes Claude, agreed to pay $1.5 billion to authors over pirated books used in
training. Open weights don't clean that up; they share the result more widely. A partner robot
that learns mostly from its own senses, its own people and outside checks owes less to that pile,
which is one more reason to keep the world as the teacher and the APIs as advisers.

## Known limits

- With-versus-without undervalues models that are redundant with each other: each saves little
  given the other. Dropping one per task softens this; Shapley values over small pools would fix it.
- The answer space for code (2^16) is a modelling choice. It scales bits for code tasks; it does
  not change which models are kept.
- The live backends were tested against a local fake server, not against OpenRouter or the GPU.
  The first live run is the real test.
