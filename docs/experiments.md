# Experiments and their code

From the Engineering Spec, "Experiment order and the Lean proofs" (agreed 2026-12-07). Each Lean
theorem in `automat-lean/AutomatTheorems.lean` is either a guardrail (a unit test here, same name)
or a prediction (an experiment checks its assumption).

| Step | Experiment | Code | Status |
| --- | --- | --- | --- |
| 0 | Guardrail unit tests | `tests/guardrails/`, `automat.reward` | Done: section 1 and section 3 theorems |
| 1 | Surprise bench, noise-floor test, timeline viewer | `automat.surprise`, `automat.bench`, `automat.viz` | Loudness and Foote baselines, run folders, viewer; text-LLM backend; MiniCPM-o text mode and audio mode (one value per second from its listen/speak step, for 1b). Next: dataset readers, replay curves |
| 1 (segmentation) | Surprise curves against human event boundaries (Pieman) | `automat.data.stories`, `automat.bench.segmentation`, `docs/segmentation.md` | MiniCPM-o "wants to talk" beats pauses; EM-LLM cuts at chance; a second listen helps a little beyond context length |
| 2 (memory) | Do boundaries predict free recall? (NFRD, 4 stories, 458 recalls) | `automat.bench.recall`, `docs/recall.md` | Two rounds (embedding match, then a judge model): recall is too blunt to decide it; weak hint that audio curves predict where recall jumps land; next is memory tested in the model |
| 2 (memory, in the model) | Two sessions: does kept memory lower surprise on part B? Dreaming: which episodes paid off | `automat.bench.carryover`, `scripts/carryover.py`, `scripts/dream.py`, `docs/carryover.md` | Surprise-picked episodes no better than random; the best episodes are worth 2× random; a learned rule gets +0.13, not yet reliable |
| 2 (memory formats) | Audio vs transcript memory per token and horizon; cached state vs re-read text | `automat.bench.omni_memory`, `kept_token_bits`, `scripts/omni_memory.py`, `scripts/kv_memory.py`, `docs/memory_formats.md` | Transcript worth ~3× audio per token, same horizon; EM-LLM surprise episodes pay off as cached state (+0.26 over text), best 10% memory so far |
| 2 (film episodes) | Picture, sound and dialogue: same cuts or separate? Which grouping makes the best memory; are kept frames worth their tokens | `automat.bench.film`, MiniCPM-o `video`/`omni` modes, `scripts/film_surprise.py`, `scripts/modality_cuts.py`, `scripts/film_memory_frames.py`, `docs/film_cuts.md` | Only seeing + hearing together cuts where all streams do; silent-picture surprise must be read in embedding space; omni episodes beat fixed chunks as memory (+0.12) but not the latest lines; a frame is worth exactly as much as the words it costs |
| 2 (KV cache eviction) | Keep-or-drop as KV cache eviction: surprise and a surprise-plus-use ledger against recency and H2O at equal cache budgets; Pieman boundaries; VRAM/RAM/SSD tiering sketch | `automat.bench.kv_evict`, `scripts/kv_evict.py`, `scripts/kv_evict_report.py`, `docs/kv_eviction.md` | Qwen3-0.6B, 8 texts: surprise beats recency and H2O at 128 to 512 slots; the ledger closes 56% of the gap to the full cache at 128 slots (H2O 15%); no rule keeps a passkey; kept tokens are names and rare words, not event boundaries |
| Partners (sections 16, 23, 24) | Two open chat models talk; each one's surprise at the other, to equilibrium | `automat.dialogue`, `docs/dialogue.md` | Code and CPU tests; first runs on the local GPU next |
| 2 (laughter) | Does LM surprise predict where audiences laugh (StandUp4AI stand-up, TED); does resolved surprise beat raw? | `automat.bench.laughter`, `scripts/laugh_surprise.py`, `docs/laughter.md` | Raw surprise adds +0.015 AUC over baselines on stand-up, +0.06 on TED; resolved measures add nothing, and setup explains laugh lines *less* (incongruity, not resolution); laugh history is the strongest cue |
| 3 | Memory with versus without | `automat.memory` (port of automat-memory) | Next PR |
| 8 (moved up) | Pokémon Red: emotional memory on the self | `automat.game`, `docs/pokemon.md` | First pass: RAM reader, text line, game events, party sheets, learning progress, PyBoy recorder. Needs the ROM to check addresses |
| 4 | Surprise player | — | Gated on steps 1 to 3 |
| 5 | Vibe bench, applause | `automat.reward.squares` guardrails exist | Not started |
| 6 | Music as a guest | — | Later |
| — | No voice, one cry, or words: learning to walk with a partner | `docs/world-map.md` II.1, `lean/AutomatCompanion.lean` section 25 | Proposed: simulation first |
| — | Language milestones: how many exchanges a beat-snake robot takes to reach an infant's milestones | `docs/world-map.md` II.2, `lean/AutomatCompanion.lean` section 29 | Proposed: MuJoCo first |

Public benchmarks come after these gates. The plan, with compute and cost, is in [benchmarks.md](benchmarks.md).

## Guardrails

| Lean theorem | Test | What the code must do |
| --- | --- | --- |
| `fun_bounded_by_resolvable_surprise` | same name | Signed resolution totals at most surprise[0] − floor |
| `noisy_tv_pays_no_fun` | same name | Pure noise from its floor pays nothing in total |
| `raw_surprise_pays_the_noisy_tv` | same name | Raw surprise pays noise at least N × floor |
| `jitter_earns_resolution_strokes` | same name | The hazard: the raw positive part pays jitter |
| `resolution_strokes_need_the_floor_first` | same name | `reward.fun` pays jitter exactly nothing |
| (empirical) | `test_pure_noise_earns_about_nothing` | Independent noise earns under 1% of the raw strokes |
| (empirical) | `test_real_resolution_is_kept` | A real fall keeps over 85% of its size under noise |
| `every_moment_has_a_square`, `squares_never_overlap`, `exactly_one_square` | same names | `read_the_room` matches Lean branch for branch |
| `landed_together_stays_landed` | same name | Rising signals never undo a shared landing |

`keeping_a_memory_never_hurts_on_average` is a prediction, not a guardrail: step 3 checks
calibration first, and a negative average is a calibration alarm.
| 2 (keep policy) | Per episode and sense (words, audio, frame, kept state): what to keep under a token budget, by floor-subtracted worth per token; calibration, recall gauge, arousal and valence | `automat.bench.keep`, `scripts/keep_values.py`, `scripts/keep_state.py`, `scripts/keep_policy.py`, `docs/keep_policy.md` | Words calibrated (r 0.41), frames not; no calibration alarm; the rule ties the latest lines (0.47 vs 0.43 at 300 tokens, 0.62 vs 0.70 at 800); the oracle gets 1.6-1.7x, so prediction and overlap are the bottleneck; 304 of 310 kept items are words; valence from the episode before predicts worth in every sense |
| 2 (Vibe-JEPA prototype 1) | V-JEPA 2's masked-future prediction error as the picture's surprise; redundancy and picture cover in V-JEPA space for the keep policy | `scripts/vjepa_surprise.py`, `scripts/vjepa_cuts.py`, `scripts/keep_policy.py`, `docs/vjepa.md` | Its cuts match shots (0.63 vs 0.29) and omni slightly better than other picture streams, not dialogue; discounting V-JEPA redundancy lifts the rule at 800 tokens (+0.046, CI [0.00, 0.10]); picture cover predicts dialogue bits saved (r 0.22-0.24) and the rule's picks cover least |
| 2 (dreaming, learned settings) | Rebuild memory from the whole film each night and learn episode size, episodic vs semantic share, V-JEPA merge threshold and the Nowak threshold per context size | `scripts/film_dream.py`, `docs/dream_settings.md` | At 2000 tokens whole-film memory beats the latest lines (0.95 vs 0.85); small contexts want gists, large ones raw episodes; learned picks beat the hand setting at 800 tokens (+0.05) but reach only half the best fixed setting; Nowak threshold rarely binds (gists barely drift) |
| 2 (dreaming, round 2) | Learn settings across films; gists rewritten by the model (Nowak drift); character stat sheets kept online | `scripts/film_dream.py --grid v2`, `scripts/dream_lifelong.py`, `docs/dream_settings.md` | Stat sheets alone ~ kept episodes at 800 tokens and add +0.04 at 2000; rewritten gists lose to copied lines (-0.09 to -0.16); Nowak sees real drift (u 0.63) but summed advantage lets 97% survive; learning across films does not transfer fine settings |
