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
| The paper (preprint draft) | [paper/automat.pdf](paper/automat.pdf), LaTeX source in [paper/](paper/) |
| A five-minute explainer | [docs/explainer.md](docs/explainer.md) |
| The long theory draft | [docs/theory.md](docs/theory.md), reference in [docs/theory-reference.md](docs/theory-reference.md) |
| The Lean proofs | [lean/](lean/): [AutomatUnified.lean](lean/AutomatUnified.lean) (one ledger, one threshold, one gate), [AutomatGeneral.lean](lean/AutomatGeneral.lean) (POMDPs, the Pareto front, meta-learning), [AutomatCompanion.lean](lean/AutomatCompanion.lean); notes in [UNIFIED.md](lean/UNIFIED.md), [GENERALISED.md](lean/GENERALISED.md) and [NOVELTY.md](lean/NOVELTY.md); earlier drafts in [lean/archive/](lean/archive/) |
| Pokémon Red experiments | [docs/pokemon.md](docs/pokemon.md), code in `src/automat/game/` |
| Hutter Prize compression test | [hutter/README.md](hutter/README.md), results in `hutter/results/` |
| Every experiment and its result | [docs/experiments.md](docs/experiments.md) |

The Lean files are written for Lean 4 and Mathlib, and each one stands alone: paste it into
[live.lean-lang.org](https://live.lean-lang.org) to check it. They were checked as they were written,
but not re-checked against the current Mathlib for this release. Please verify them, and open an
issue for any that fail. `tests/guardrails/` has one Python test per theorem
the code relies on, with the same names.

### Pokémon Red: bring your own ROM

No ROM, save file, emulator state or game asset is in this repository, and none ever was.
Species and move names are read at start-up from a ROM you dump from your own cartridge; the
paths are in `.gitignore` (`roms/`, `*.gb`, `*.gbc`, `*.sav`, `*.state`). Pokémon is a trademark
of Nintendo, Creatures Inc. and GAME FREAK inc.; this project is not affiliated with them.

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
