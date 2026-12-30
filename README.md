# AUTOMAT

A robot that doesn't wait to be prompted: a partner, not a pet, a tool or an assistant. AUTOMAT
measures surprise, shared resolution and the "vibe" of a room, and turns them into reward, memory
and timing. The research draws on active inference and asks what a learner needs in order to keep
learning beside someone.

This repository is the public, dated record of that work: the theory, the Lean proofs, the code
and every measured result, including the ideas that didn't help. The git history carries the dates.

## Where to start

| What | Where |
| --- | --- |
| The papers | [Evolution](paper/evolution.pdf) (the theory and the experiments), [The Infinite Turing Test](paper/infinite-turing-test.pdf) (partners), [Keep What Pays on the Hutter Prize](paper/hutter.pdf), [Sippin' LEAN at the Pool Party](paper/lean-walkthrough.pdf) (the walkthrough of the Lean proofs), [What ifs](paper/whatifs.pdf). LaTeX sources in [paper/](paper/); [automat.pdf](paper/automat.pdf) is the earlier combined draft |
| A five-minute explainer | [docs/explainer.md](docs/explainer.md) |
| The long theory draft | [docs/theory.md](docs/theory.md), reference in [docs/theory-reference.md](docs/theory-reference.md) |
| The Lean proofs | [lean/](lean/): [AutomatTheorems.lean](lean/AutomatTheorems.lean) (the first sections), [AutomatPool.lean](lean/AutomatPool.lean) (the pool and the first law), [AutomatSync.lean](lean/AutomatSync.lean) (followers and mirrors), [AutomatUnified.lean](lean/AutomatUnified.lean) (one ledger, one threshold, one gate), [AutomatGeneral.lean](lean/AutomatGeneral.lean) (POMDPs, the Pareto front, meta-learning), [AutomatCompanion.lean](lean/AutomatCompanion.lean); notes in [UNIFIED.md](lean/UNIFIED.md), [GENERALISED.md](lean/GENERALISED.md) and [NOVELTY.md](lean/NOVELTY.md); earlier drafts in [lean/archive/](lean/archive/) |
| Pokémon Red experiments | [docs/pokemon.md](docs/pokemon.md), code in `src/automat/game/` |
| Hutter Prize compression test | [hutter/README.md](hutter/README.md), results in `hutter/results/` |
| Every experiment and its result | [docs/experiments.md](docs/experiments.md) |

The six Lean files the papers cite are `AutomatTheorems`, `AutomatGeneral`, `AutomatCompanion`,
`AutomatUnified`, `AutomatPool` and `AutomatSync`. Each imports only Mathlib, so each also checks on its own in
[live.lean-lang.org](https://live.lean-lang.org). To build them all:

```bash
cd lean && lake exe cache get && lake build     # Lean 4.37.1, Mathlib v4.37.1
```

`AutomatPool.lean` and `AutomatSync.lean` were checked against Mathlib on Lean 4.37.1 with standard axioms only. The
others were checked as they were written and not all re-checked for this release. Please open an
issue for any that fail. `tests/guardrails/` has one Python test per theorem
the code relies on, with the same names.

### Pokémon Red: bring your own ROM

No ROM, save file, emulator state or game asset is in this repository, and none ever was.
Species and move names are read at start-up from a ROM you dump from your own cartridge; the
paths are in `.gitignore` (`roms/`, `*.gb`, `*.gbc`, `*.sav`, `*.state`). Pokémon is a trademark
of Nintendo, Creatures Inc. and GAME FREAK inc.; this project is not affiliated with them.

## Rerun each experiment

Each row is an experiment reported in the papers, the command that reruns it, and the result the
paper reports. Models and datasets are downloaded or pointed to as each doc explains; GPU rows
need `uv sync --extra gpu`. Small runs with few seeds: expect the same direction, not the same digits.

| Experiment (paper) | Command | Reported result | Details |
| --- | --- | --- | --- |
| Pokémon Red, the deep end: pixels in, presses out (*Evolution*) | `uv run automat game deep --rom roms/pokemon_red.gb --out runs/deep-s0 --seed 0` (seeds 0 to 2) | Every run reaches Route 1; about 66k steps on average over 3 seeds | [docs/pokemon.md](docs/pokemon.md) |
| Pokémon Red with a partner sending messages (*Infinite Turing Test*) | the same, adding `--partner minicpm` | The partner's messages did not ground | [docs/pokemon.md](docs/pokemon.md) |
| Two chat models talk freely (*Infinite Turing Test*) | `uv run automat dialogue run --turns 60 --temperature 0 0.7 1.0 --flip-after 0 4 --seed 0 1` | Every conversation settles at a low-surprise rest point (fitted gain 0.64 to 0.91) | [docs/dialogue.md](docs/dialogue.md) |
| KV-cache eviction by surprise (*Evolution*) | `python scripts/kv_evict.py MODEL_DIR DATA OUT/ppl --tokens 2048 --skip-passkey`, then `scripts/kv_evict_report.py` | Surprise beats recency and H2O at 128 to 512 slots | [docs/kv_eviction.md](docs/kv_eviction.md) |
| Audience laughter (*Evolution*) | `python scripts/laugh_surprise.py score ...`, then `... eval` | Raw surprise adds a little over baselines; resolved surprise adds nothing | [docs/laughter.md](docs/laughter.md) |
| Prediction markets, paper trading (*Evolution*) | `uv run automat markets fetch --since 2025-06-01`, then `uv run automat markets backtest --frac 0.5` | See the doc | [docs/markets.md](docs/markets.md) |
| Story memory: which episodes to keep (*Evolution*) | `uv run python scripts/carryover.py ../data`, then `scripts/dream.py` | Surprise-picked episodes no better than random | [docs/carryover.md](docs/carryover.md) |
| Hutter Prize test, our compressors (*Hutter*) | `cc -O2 -ffp-contract=off -mavx2 -mfma -DTREE -DLSTYPE -DLRATE=8.f -o ac5 hutter/ac5.c -lm`, then `./ac5 c -m 22 enwik9 enwik9.ac5` and `./ac5 d enwik9.ac5 out` | ac5: 149,693,011 bytes total, round trip verified (ac3: 152,150,023) | [hutter/README.md](hutter/README.md) |
| Our ideas inside the record holder's code (*Hutter*) | apply `hutter/fx2-cmix/ours-vs-upstream-83f2603-v2.diff` to upstream `83f2603`, build with `-fwrapv` | 0.63% worse than the unmodified program (101,041,341 vs 100,404,064 bytes) | [hutter/fx2-cmix/README.md](hutter/fx2-cmix/README.md) |
| Guardrail tests for the theorems | `uv run pytest` | All pass | `tests/guardrails/` |

## Setup

All machines use [uv](https://docs.astral.sh/uv/) and the same `uv.lock`.

| Machine | Command | Role |
| --- | --- | --- |
| Laptop | `uv sync` | Analysis, tuning, figures, tests. No torch |
| local GPU box, rented GPUs | `uv sync --extra gpu` | Inference: writes surprise traces |

```bash
uv run pytest                                   # tests, including the Lean guardrails
uv run automat bench surprise --config configs/bench.example.yaml
uv run automat viz timeline runs/<run folder>   # one HTML file per clip, in <run>/figures/
uv run automat schema export                    # rewrites schema/automat-events.v0.json
uv run automat mixer run --config configs/mixer.sim.yaml   # many model APIs in one mixer, offline
```

## Layout

```
src/automat/
  schema/     event types v0 and the append-only JSONL log: the only contract between parts
  data/       one common format for stand-up, podcasts and anything else; splits by whole show
  reward/     resolution, the noise floor, the four squares
  surprise/   the model-agnostic interface (Clip in, Trace out) and its backends
  bench/      step 1: configs, run folders, trace cache, peak matching
  viz/        the timeline viewer
  mixer/      model APIs as predictors in one context mixer, kept or dropped by price (docs/mixer.md)
              (design for turning it into a swarm service: docs/swarm.md)
tests/guardrails/   one test per Lean theorem, same names as in AutomatTheorems.lean
schema/             the exported JSON Schema, pinned by other codebases (the Rust web app)
configs/            run configs
runs/, cache/       outputs, git-ignored
```

## Rules

- Packages talk through the event schema and run folders, never each other's internals.
- Raw audio and video never go in git or in events. Configs point to them.
- Every run writes one folder: its config, git commit, machine and traces. Figures are rebuilt
  from run folders on any machine.
- Parameters are tuned on train and dev only. The test split is scored once, against a gate
  committed beforehand.
- Ported code carries a one-line provenance header.

## License

MIT. See [LICENSE](LICENSE). The one exception is `hutter/fx2-cmix/`, which changes GPL-3 code and
is GPL-3; see its README.
