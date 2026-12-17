# Step 8: Pokémon Red, emotional memory on the self

The plan is in the Engineering Spec ("Pokémon Red: emotional memory on the self"). In short:
AUTOMAT plays Pokémon Red itself, so its surprise is about the results of its own actions. It logs
surprise and learning progress with one slot per party Pokémon, keeps surprise-cut episodes, and is
interviewed at each badge ("did you have fun, what were the best parts?"). Its answers are scored
against its own log. A yoked watcher that sees the same game but never acts is the control.

It needs only self-surprise, not laughter or an audience, so it moves ahead of the laughter step.

## The ROM

Never committed. Dump it from a cartridge you own (a GB Operator or similar) and save it as
`roms/pokemon_red.gb` at the top of this repo. `roms/`, `*.gb`, saves and emulator states are all
git-ignored. Another path works with `--rom`. The English Red/Blue ROM is assumed for the RAM
addresses and name tables.

## First pass (this code)

`automat.game` turns the emulator into the same kind of data the rest of the repo uses.

| Piece | File | What it does |
| --- | --- | --- |
| RAM reader | `ram.py`, `state.py` | Place, party (HP, level, moves, status, a stable slot ID per Pokémon), battle and opponent, badges, money, Pokédex, story flags, dialogue box text |
| Names | `rom.py` | Species and move names read from your ROM at start-up, checked against Rhydon and Pound; numbered names if the ROM doesn't match |
| Text line | `render.py` | One line per step, the input for Qwen3-8B surprise |
| Game events | `events.py` | Map entered, battle start and end (rival tagged), joined or left party, fainted, level up, evolved, caught, badge, whiteout, story flags, stuck. Logged as `GameEvent` in the shared schema |
| Party sheets | `sheets.py` | One running sheet per party slot and the rival, updated every step, tidied at night |
| Learning progress | `progress.py` | Fall in prediction error over a window, per slot |
| Emulator and recorder | `emulator.py`, `record.py`, `policy.py` | PyBoy wrapper (the `game` extra) and a run folder writer, with a biased random walker as a stand-in player |

```bash
uv sync --extra game
uv run automat game record --out runs/red-random-0 --steps 5000 --frame-every 10
```

To start somewhere more interesting than the bedroom, play to the point you want in PyBoy's own
window (`uv run --extra game pyboy roms/pokemon_red.gb`), press Z to save a state (written as
`roms/pokemon_red.gb.state`, git-ignored), then pass `--start-state roms/pokemon_red.gb.state`.

Until the player has a name, the state is marked `started: false` and the line reads "Intro, no
game yet", because map 0 is only a default there. Dialogue counts once it reads the same on two
steps in a row, so half-typed lines are dropped.

A run folder holds `states.jsonl`, `lines.txt` (one text line per step), `events.jsonl`
(`ActionTaken` and `GameEvent`), `frames.npy` if asked, `sheets.json` and `config.json`.
`config.json` records `rom_names_ok`, which is false when the name tables were not found.

### Party sheets: what carries over from the film memory work

Running per-character stat sheets, updated after every episode and tidied at night, did about as
well as kept episodes on the films, and adding them helped on top. Gists suited small contexts and
episodes large ones. Gists rewritten by a model in its own words did worse. So the sheets keep game
text verbatim, never a model's paraphrase, and serve as the small-context memory beside kept
episodes.

## Stage 2: the core online learning loop

`agent.py` runs it on RAM and text only. Each option, AUTOMAT picks by curiosity (how unsure it
is what the option does here, `predict.py`), the harness runs it (`options.py`: walk until
something changes, A, B), and every step:

- each slot (map, SELF, text, each party Pokémon, the opponent) feels surprise in bits from an
  online count model with backoff, then learns from what happened;
- learning progress is tracked per slot;
- episodes are cut at surprise or hard edges and kept with their transitions (`episodes.py`);
- party sheets are updated;
- skills nucleate and dissolve by description length (`skills.py`, Lean section 10).

With memory on, a surprise peak recalls kept episodes from the same place and replays them into
the predictors. The count models stand in for the Pokémon JEPA until stage 3.

**Repeat test** (`repeat.py`): the same stretch from one save state, again and again, three ways:
`reset` (nothing carried over), `learn` (predictors carried over but fading between repeats) and
`memory` (as learn, plus recall). Online learning shows as surprise falling across repeats in
learn and memory but not in reset.

```bash
uv run automat game repeat --out runs/red-repeat --repeats 5 --seeds 3 --options 300
```

## Stage 2b: the journey to Viridian, and JEPA data

```
uv run automat game journey --out runs/red-journey1 --options 10000 --data
```

One long life with memory on, from the Bulbasaur save, until AUTOMAT enters
Viridian City (`--goal-map 1`) or runs out of options. The frontier planner now
weighs each frontier tile by distance, plus a cost for maps it has visited a
lot, minus a pull toward maps where its own surprise is still falling
(learning progress). It keeps one target until it gets there.

The run saves a state the first time it enters each map (`states/`), and
writes `events.json` and `summary.json`. With `--data` it also writes
`jepa/chunkNNNN.npz`: grayscale frames (144x160 uint8), the button pressed, and
a small RAM vector (map, x, y, battle, party species/level/HP, opponent HP,
text on) for every step. That is the training set for the stage 3 JEPA. These
files stay on the machine that ran them; they hold game frames, not the ROM.

The first journey runs (three seeds) all reached Route 1 and none reached
Viridian: AUTOMAT lost a fight, whited out to Pallet and walked straight back
in, 7 to 9 times a run. So the agent now has drives (`drives.py`), the
pragmatic half of choosing in active inference. Fainting is a dispreferred
outcome, and AUTOMAT learns, from its own battles, how likely each battle
option (fight, or the new run) is to end in fainting at each HP band, and how
dangerous a battle on each map is. Options pay for that risk, and frontiers on
dangerous maps cost more when HP is low. It also learns heal places: where its
lead's HP rose outside a battle (talking to Mom, later a Pokémon Center). With
low HP it walks back to the nearest one and presses A. Nothing says where to
heal or what is dangerous. The summary now carries mean surprise per 2,000
steps, faints, heal places and the learned risks.

Round 3 traced long stalls to AUTOMAT's own map: a door's warp shows in RAM a
step after the press, so every door read as a wall, the map fell apart into
single rooms, and with no frontier left it sat in Blue's house. Late warps are
now credited to the press, and a wall needs three blocked presses.

Round 4 (57518d1, 20,000 options, three seeds): all three reached Viridian
City, at steps 26,768, 20,446 and 20,642 (about a minute of wall time each).
Surprise stayed at 3 to 6 bits per step to the end instead of collapsing. Each
run learned the Route 1 to Viridian edge and 7 to 11 door pairs. Still open:
6 to 8 whiteouts per run, two seeds arrived on 2 HP, and no heal place was ever
learned (it never talked to Mom with low HP).

## Stage 3: the first JEPA

```
uv sync --extra gpu --extra game
uv run automat game jepa-train --data runs/red-journey-s0 runs/red-journey2-s0 runs/red-journey4-s0 --out runs/jepa1
```

`jepa.py` trains on the journey data: a conv encoder turns a screen (downsampled
to 72x80) into a 256-d latent; a predictor, given that latent and the button,
predicts the next screen's latent. The target is a moving average of the encoder
(I-JEPA / V-JEPA style), standardised per dimension, so an error of 1.0 means
no better than guessing the average screen. The predictor starts from "nothing
changes" and learns the change the button makes. A variance term keeps the
latents from collapsing.

`report.json` answers three questions: does it beat "nothing changes", on seen
places and on a held-out map (Blue's house by default, never trained on); is
its error high where the game really surprises (map change, battle start, text
appearing) and low on an ordinary walk; and can a linear read-out recover
position, battle and text from the latent alone.

Two less-harness switches on `game journey`: `--start-state ""` starts from
power-on, so AUTOMAT plays the intro and naming itself, and `--no-macros`
drops the fight/run button sequences so battles are plain presses.

The swap test, first half: `game journey --jepa runs/jepaN/jepa.pt` lets a
frozen JEPA ride along with the count-model agent and logs both surprises per
step. `summary.json` gets a `swap` block: for each signal, how well it separates
real events (map change, battle start, text appearing) from an ordinary step
(AUC), on maps the JEPA trained on and on new ones, and whether it falls on a
new map as AUTOMAT gets to know it (last 300 steps there over the first 300).

Swap test results so far (one seed, from Viridian, Route 22 new to the JEPA):
the count models mark events (map change, battle start, text) at AUC 0.78 on
the new route; a frozen JEPA at 0.28, below chance; a JEPA whose predictor keeps
learning (`--jepa-online`) at 0.48. Habituation: on Route 22 the count models'
surprise fell to 0.29 of its early level, the frozen JEPA's stayed at 1.0, the
learning JEPA's fell to 0.285. So learning online gives the JEPA habituation
but not yet event marking. (The event test leans toward the count models: the
events are defined from the same RAM fields they predict.) A bisect also showed
that rechecking old walls cost Viridian; it is off by default. In Red the road
north of Viridian stays blocked until Oak's Parcel is delivered, which no run
has done yet.

Video JEPA (`--context 4`) and the SLAM test (`game slam`), on a fresh 10,000-step
run from Viridian that neither JEPA trained on (732 true places):

| source | places made | precision | recall | F1 | route agreement |
| --- | --- | --- | --- | --- | --- |
| raw pixels | 821 | 0.944 | 0.841 | 0.89 | 0.656 |
| image JEPA (jepa5) | 915 | 0.984 | 0.829 | 0.90 | 0.754 |
| video JEPA (jepa6) | 2,928 | 0.893 | 0.361 | 0.51 | 0.358 |

The image latent recognises places from sight alone a little better than pixels,
and its map's distances track real walking distances better. The video latent
also encodes how it got there, so one spot reached from two directions reads
as two places. Video predicts a new route better (0.24 of baseline against
0.40) but marks events worse. Place from one frame, events from a clip.

Stage 5: `game journey --places runs/jepa5/jepa.pt` takes position away from
AUTOMAT. It no longer gets the map id or x, y from RAM; each screen's image-JEPA
latent either matches a place on its own map (a loop closure) or adds a new one
(`places.py`), and its walls, doors, frontiers, heal places and routes are all
built on those place ids. RAM still supplies dialogue, battle and party, and is
used to score: `summary.json` gets a `place_map` block with the SLAM scores of
the map it built while playing.

First stage 5 runs (f77df1e, from the Bulbasaur save, 3 seeds): with no RAM
position at all, AUTOMAT reached Viridian on 2 of 3 seeds (steps 31,449 and
32,928, against 14,500 to 20,600 with RAM position). The map it built while
playing scored precision 0.99 to 1.00, recall 0.95 to 0.98, route agreement
0.76 to 0.98. The third seed stalled in Pallet: one tile split into several
places, so a step that is really blocked never became a wall and its last
frontier never closed. Known gaps: whiteout and map_entered events need a map
change, so they never fire in this mode, and a whiteout's full heal may be
learned as a heal place.

`game attempts` plays the same stretch again and again from one save and logs
split times per milestone (default Route 1, then Viridian), gold segments, sum of
best and personal best (`splits.json`). By default one agent plays every attempt
and keeps what it learned; `--fresh` gives each attempt a new agent. Memory
against fresh tests `keeping_a_memory_never_hurts_on_average`. The place map
now blanks the player sprite (its facing had split one tile into several
places), journeys log true events even with a place map, and every journey's
`swap` block scores a "place" signal: the count models' surprise at where it
ended up.

Overnight results (61b829f). Five attempts from the Bulbasaur save, split times
in steps to Viridian, seeds 0 and 10:

| position | memory | personal best | sum of best | reached Viridian |
| --- | --- | --- | --- | --- |
| RAM | kept | 631, 1,124 | 597, 1,124 | 10 of 10 |
| RAM | fresh | 14,546, 19,721 | 14,269, 19,575 | 10 of 10 |
| latent map | kept | 1,852, 2,040 | 1,306, 2,040 | 8 of 10 (all but attempt 0) |
| latent map | fresh | 4,080, 27,963 | 3,553, 27,626 | 5 of 10 |

Memory across attempts cuts the time to Viridian 10 to 30 times, with either
position source: the first clean evidence for
`keeping_a_memory_never_hurts_on_average` in the game. Faints pile up with
memory (it rushes through grass at low HP). Blanking the player sprite kept
precision near 1.0 but lowered recall (0.78 to 0.92 from 0.95 to 0.98), so it
needs another look. Place-level surprise marks events below chance (AUC 0.18 to
0.34): on these runs, surprise at where it ended up is high on ordinary walking
in new places, not at map changes or battles.

## Not checked yet

The RAM addresses come from the Data Crystal RAM map and pret/pokered, and the ROM name offsets and
map IDs from pret, but none has been checked against a live ROM. The tests use synthetic memory,
and the recorder has only been smoke-tested on a blank ROM. First job once the ROM is here: record
a few hundred steps from a new game and check the text lines read right (Pallet Town, Red's house,
Oak's lab, the first Pokémon).

## Next

1. Check addresses on the real ROM; fix any that are off.
2. Signal pilot: record random-walker and human play, run Qwen3-8B surprise over `lines.txt` and
   MiniCPM-o over frames and audio. Check that grinding stays flat in learning progress and gym
   fights peak.
3. Option harness: pathfinding and a short list of moves, so AUTOMAT can pick and predict.
4. Commit the gates for the six tests, then run 1 with the yoked watcher.

## Later: DDCM as the picture memory

Denoising Diffusion Codebook Models (Ohayon, Manor and Michaeli, ICML 2025) turn an image
into a short list of indices into fixed noise codebooks, and can redraw it. Idea: keep one
DDCM code per place on the latent map (or per episode keyframe), so the map holds where and
when and DDCM holds what it looked like. Dreams could then be rendered, and the rate (steps,
codebook size) becomes a gist knob: sleep re-encodes old places at a lower rate. Parked as too
expensive for now: it needs a diffusion model of Game Boy screens trained first (a few hours
on the local GPU). Not a replacement for the map: DDCM index lists are not a similarity space,
so they cannot recognise a return or merge duplicate places.


## Stage 5b results: merging duplicate places, and the "jump" signal

Latent journeys from the Bulbasaur save, image JEPA (jepa5), 30k options, merging on, sprite blanked.

| run | goal step | merges | precision | recall | F1 | nodes/place | route agr. | AUC count | AUC place | AUC jump |
|---|---|---|---|---|---|---|---|---|---|---|
| latent3 s0 | 40,795 | 164 | 1.000 | .937 | .967 | 1.47 | .813 | .699 | .292 | .268 |
| latent3 s1 | 4,083 | 1 | .997 | .923 | .959 | 1.11 | .935 | .528 | .177 | .292 |
| latent3 s2 | 34,311 | 150 | .994 | .965 | .979 | 1.36 | .861 | .699 | .285 | .298 |
| latent2 (no merge) | 2 of 3 | – | – | .78–.92 | .88–.95 | 1.12–2.89 | .79–.97 | .53–.74 | .18–.34 | – |

Merging by ways out restores recall (.94–.97) and cuts duplicates, with precision unchanged; Viridian on 3 of 3.
The jump signal is below chance at marking events, like place-level surprise, and does not habituate. Only the count models mark events.
Likely cause, not yet checked: the event is logged on the step where the fade or text is already on screen, so consecutive frames look alike there and the jump is small. Next: score the jump over a window around the step, or take the step's largest jump.

### The JEPA marks battles and map changes, a few steps late

A logging bug gave every press of an option the last press's JEPA error and jump; fixed in 8058c98.
Re-scored with each signal shifted by a lag (red-latent4, online image JEPA, seen maps):

| signal | battle, lag 0 | battle, lag +1 | map, lag +2 | text, any lag | max over next 4 steps: battle / map |
|---|---|---|---|---|---|
| JEPA error | .63–.77 | .90–.97 | .77–.86 (s1: .55, 11 events) | ≤ .58 | .96–.98 / .70–.86 |
| count models | .84–.91 | .25–.45 | .60–.70 | .69 at lag 0 | .70–.85 / .53–.66 |
| jump | .31–.38 | .43–.47 | .50–.70 | ≤ .37 | ≈ .45 / ≈ .3–.55 |

The RAM flag flips first and the swirl or fade plays out over the next steps, so the JEPA's surprise peaks when AUTOMAT sees it, one to four steps after the flag.
Scored that way, the JEPA marks battles better than the count models (.96–.98 against .70–.85).
Text boxes are not marked by any picture signal: the box types out slowly, and a walk step moves the whole screen more.
The jump (distance between consecutive latents) is no use at any lag and is dropped as an event signal.
`analyse` now also reports `_late` AUCs (the max over the step and the next 4), overall and per kind.

## Stage 6: hearing the game

`--audio` turns on sound emulation. Each step's samples become a 16-band log spectrum plus loudness; spectra are matched to prototypes ("sounds it knows", silence is its own); the audio surprise is Witten-Bell surprise in bits at this sound following the last. `flux` is the cosine distance between consecutive spectra.

red-audio s0/s1/s2 (latent map, online image JEPA, audio), all reached Viridian (36,826 / 39,480 / 33,468 steps), 6–8 min each, about 1,330–1,355 sounds. AUC on seen maps, `_late` = max over the step and the next 4:

| signal | event (lag 0) | event, late | map, late | battle, late | text, late |
|---|---|---|---|---|---|
| count | .70–.74 | .53–.59 | .67–.74 | .67–.75 | .47–.54 |
| place | .26–.31 | .19–.23 | .65–.73 | .38–.45 | .09–.13 |
| JEPA | .36–.38 | .57–.58 | .80–.84 | .985–.987 | .44 |
| jump | .20–.23 | .15–.20 | .29–.43 | .47–.56 | .05–.09 |
| audio | .66–.68 | .61–.65 | .74–.78 | .67–.73 | .58–.62 |
| flux | .41–.43 | .23–.24 | .40–.42 | .34–.35 | .18–.20 |

Audio surprise is the only signal that marks text boxes above chance, and the best single signal over all events. The JEPA stays far ahead on battles and map changes. Flux, like the picture jump, runs backwards: raw change is commoner on ordinary steps than at events. Surprise (improbability under a learned model) works in both senses; raw change does not.
The trajectories differ from red-latent4 with the same seeds, so sound emulation or per-frame ticking changes the game's timing; not chased.
Next: one surprise from the JEPA and audio together, and replace the RAM count models with it.

## Stage 6b: one surprise from sight and sound; episodes cut by the senses

`senses` = the larger of the running z-scores of the JEPA's error and the audio surprise. `--senses-cut` cuts episodes where it spikes, with no cut at RAM's map and battle flags. `episode_cuts` scores the boundaries: precision = cuts that fall at a true event (new map, battle, text box) or up to 4 steps after it; recall = events with a cut within 4 steps.

| runs (seeds 0/1/2) | reached Viridian | cut precision | cut recall | senses AUC late: all / map / battle / text |
|---|---|---|---|---|
| baseline (count surprise + RAM edges) | 36,826 / 39,480 / 33,468 | .29–.31 | .46–.47 | .64–.66 / .82–.83 / .96–.97 / .54–.56 |
| `--senses-cut` | 39,720 / 33,376 / no | .37–.44 | .41–.44 | .65–.67 / .82–.85 / .96–.97 / .52–.57 |

Cutting at what it sees and hears instead of RAM lands boundaries on events more often (precision up a third) and misses a few more. Seed 2 did not reach Viridian with senses cuts; with three seeds, luck or cost is open.
The combined signal's late AUC (~.65) is the best single number; it takes battles from the JEPA and beats both senses on map changes. Text boxes stay weak.

## Related: a multimodal JEPA on Pokémon Red (Campese & Moschitti, ICML 2026 workshop)

"From Offline Trajectories to Online Adaptation: A Multimodal JEPA Pretraining Study on Pokemon Red" (https://icml.cc/virtual/2026/83721; only the abstract is public). They pretrain a JEPA on pixels plus RAM from offline trajectories, freeze it and train PPO on a game reward; on 48 held-out start states frozen JEPA beats DINOv3, random init and fine-tuning by 2–8x in reward, and roughly matches DreamerV3 with lower variance.

Differences: they fuse RAM into the encoder and train for reward; AUTOMAT's JEPA sees pixels (and now sound) only, has no reward, and is scored on what its surprise marks and how far its own map takes it. Agreements: fine-tuning the encoder degraded their representation (event-progression probe error x3.7), as learning the encoder online made our error drift, so we learn only the predictor online; and diverse biased-random data beat expert data, as our JEPA is trained on the curious agent's own runs.
Worth borrowing: their probe set (event progression, map, party HP). A party-HP probe off the screen is what it takes to strip HP from RAM. A head-to-head needs their code or numbers per milestone, which the abstract does not give.

## Stage 7: battle and HP read off the screen

`reader-train` fits a ridge read-out from the screen to three facts (battle on, lead HP bar, opponent HP bar; the bars on battle screens only), from the frozen image JEPA's latent and from the 72x80 pixels, and keeps the better per fact. RAM labels the training screens only. `journey --reader` then tells AUTOMAT battle and HP as read; outside a battle it carries the last bar it saw.

Trained on 54k screens (seeds 10, 11), validated on 24k (seed 12):

| fact | pixels | JEPA latent | baseline |
|---|---|---|---|
| battle (accuracy) | .987 | .980 | .506 (majority) |
| lead HP bar (mean abs. error) | .107 | .147 | .244 (mean bar) |
| opponent HP bar (mean abs. error) | .030 | .058 | .277 (mean bar) |

Pixels win on all three: the image JEPA's latent keeps what changes from step to step, not the length of a thin bar.

Journeys (latent map, online JEPA, audio, 30k options), reader on against off:

| seed | reader: goal step, whiteouts | no reader: goal step, whiteouts |
|---|---|---|
| 0 | 28,801, 10 | 36,826, 13 |
| 1 | 23,933, 7 | 39,480, 11 |
| 2 | 21,097, 3 | 33,468, 9 |
| 3 | 36,000, 9 | 26,324, 7 |
| 4 | 21,877, 9 | 37,773, 12 |
| 5 | 39,512, 11 | 29,263, 13 |

All six reach Viridian reading battle and HP off the screen (mean 28,500 steps, 49 whiteouts) against 33,900 and 65 with RAM. The seed spread is large: no worse, perhaps better. In play the reader agreed with RAM on battle 98.4–98.9% of steps, with an HP-bar error of .11–.15.
Still from RAM: dialogue text, levels, species and max HP (the bar's scale), the opponent's identity, the goal.

## Stage 8a: a detail-keeping JEPA (no gain) and errands (no Parcel)

**Full resolution.** jepa7 (72x80) and jepa8 (144x160), same data (read-data10, 11; older runs could not be joined then, fixed in da61d6a). jepa8 trained 4.3x longer (456 s against 106 s), predicted a little better (val ratio .186 against .212) and read a little worse: battle .968 against .984, HP-bar error .178 against .158 (mean-bar .245). Readers on the held-out seed still chose raw pixels for all three facts (HP .107 pixels, .159 jepa7, .167 jepa8). Resolution is not what loses the bar: one global latent trained to predict the next screen spends itself on the layout. A grid of patch latents (I-JEPA style) is the next candidate, not more pixels.

**Errands** (`--errands`: poke new walls with A, remember who answered, relisten after a story change and retry the walls in front of them). Six runs toward Route 2 (goal map 13), 60k options, latent map and screen reader:

| run | Viridian at | Mart (42) | story changes / talk places | whiteouts |
|---|---|---|---|---|
| errands 0/1/2 | 23,312 / 35,804 / never | never | 3 / 55–145 | 4–14 |
| baseline 0/1/2 | 26,677 / 24,499 / 23,459 | never | – | 9–14 |

No run entered the Viridian Mart, where the Parcel errand starts, so the errand loop never met the real story. Errands cost time (talking to every sign and wall, and dismissing the text) and pushed more choices to curious mode. After Viridian the frontier wandered (one run into the school, map 43) without finding the Mart's door.
Reading: the fixed goal and the one running surprise signal are the problem, as the generalised theorems predict (fun as a drop in one signal pays for quiet places). Next: learning progress per place on the sight map as the pull, instead of a goal map.

## Stage 8b: fun region by region (`--region-lp`)

Learning progress per place on its own map (each place's surprise over its last 16 visits, summed over the place and its neighbours) pulls the frontier, and wear is counted per region. Six runs toward Route 2, 60k options, latent map and screen reader:

| | places on its map | regional fun (bits) | running-signal drop (bits) | Viridian at | Mart |
|---|---|---|---|---|---|
| region 0/1/2 | 2,371 / 1,760 / 1,556 | 13,328 / 13,075 / 11,036 | 7.1 / 9.6 / 7.7 | 33,756 / 21,521 / 51,332 | seed 2 at 54,894 |
| global 0/1/2 | 1,721 / 1,211 / 1,421 | 12,382 / 9,332 / 11,061 | 8.9 / 8.8 / 10.6 | 26,677 / 24,499 / 23,459 | never |

As the bound predicts, paying for fun place by place sends it to more places (1,896 against 1,451 on average) and it resolves more surprise in total, while the running-signal drop, the measure that pays for quiet, is about the same or lower. It reaches Viridian later (median 33,756 against 24,499) because it explores Pallet and Route 1 more fully first. One run reached the Viridian Mart, the first in any run; none reached Route 2 within 60k options.
Oddity: global1 counted 3,822 faints with 10 whiteouts; likely the screen reader's HP bar flickering at zero, not chased yet.

## Stage 8c: long runs, memory at look-alike places, and a first (flat) Pareto sweep

**Long runs** (200k options, `--region-lp --errands`, goal Route 2): Viridian at 39,283 / 35,021 / 31,905, then 250k+ steps more without ever entering the Mart. Errands saw 3 story changes and 60–218 talk places. The Parcel is not a question of time: something after Viridian keeps it out of the Mart. Not yet diagnosed.

**Memory at look-alike places** (60k, latent map, reader; aliased = a place id that stands for more than one true tile, second half of the run):

| | Viridian at | aliased steps, mean surprise | unique steps, mean surprise |
|---|---|---|---|
| memory 0/1/2 | 26,677 / 24,501 / 23,459 | 75–149, 10.0–10.8 | 6,511–7,885, 5.5–5.9 |
| no memory 0/1/2 | 28,826 / 35,286 / 33,199 | 123–228, 6.9–10.5 | 7,456–9,722, 4.9–6.0 |

Memory gets there sooner on every seed, but it does not cut surprise at look-alike places; if anything they stay as surprising. That fits how this memory works: recall replays episodes into count models keyed on the place id, so it cannot tell two look-alike tiles apart by their history. Memory that reduces aliasing has to condition on the path (where it came from), which is the next thing to build. Aliased places are 1–2% of steps.

**Pareto sweep** (episodic store 25 to 2,000; skill price 0.25 to 4; seeds 0, 1): every memory-on run of a seed took exactly the same path. The store never fills where it matters (recall takes the top three episodes, and those survive any budget), and skills are named but never chosen as actions. Turning memory off is the only knob that changed anything (2k–11k steps slower). So there is no front to trace yet: the costs have to feed back into behaviour first (a store small enough to bind, recall by path, and skills the planner can use).
Price 4 named 3 skills and price 0.25 named about 2,900; runs that pay only over a whole life (`pays_only_over_a_life`) number 160 at price 4 up to 4,100 at 0.25 — the across-task count exists but nothing yet spends it.

**Bug**: `faints` in the summary reaches 3,822 and 13,121 in two reader runs while whiteouts are normal; most likely the screen reader's HP bar flickering through zero.

## Stage 8d: story flags and dialogue off the harness

reader2 adds a text-box fact (pixels, 99.4% on a held-out seed against 63% always-no). `--read battle,hp,text` takes dialogue from the screen (the box's pixels are its token); `--story-signal surprise` replaces the RAM story-flag count with what it notices: someone it heard before says something new, or new words come up without A.
Six runs, 100k options, region fun plus errands, goal Route 2:

| | Viridian at | Viridian buildings | "story changes" | whiteouts |
|---|---|---|---|---|
| stripped s0/s1/s2 | 50,250 / never / 77,775 | none | 108 / 275 / 74 | 15 / 1 / 7 |
| flags + RAM text s0/s1/s2 | 28,629 / 35,021 / 73,046 | school, house, Mart (146,883) / none / school, Pokémon Center | 4 / 3 / 3 | 13 / 7 / 24 |

Stripped is worse, and the reason is plain: "new words come up unasked" fires all the time once words are pixel tokens (signs, partial boxes as they type), so it saw 74–275 story changes and spent its time on errands back to people it had already heard. The signal has to be narrower: only a known speaker saying something new.
The flags runs did go through Viridian doors: seed 0 entered the Mart at 146,883 and seed 2 found the Pokémon Center. None reached Route 2 in 100k options.
Still wrong: two flags runs logged 7,168 and 11,820 faints with battle agreement .79 and .71 (the stripped runs .99); not yet understood.

## Stage 8e: battle-blind (`--battle-blind`)

No battle flag, no opponent, no fight or run macros: a battle is just more screens to the agent (HP still read off the bar when one shows). Six seeds each, 60k options, latent map and reader, goal Viridian:

| | reached Viridian | goal step mean (median) | whiteouts | place map F1 |
|---|---|---|---|---|
| blind | 0 of 6 | – | 5–47 | .92–.98 |
| seeing | 6 of 6 | 37,054 (36,842) | 6–11 | .96–.997 |

Not addition by subtraction, at least not yet: blind, a battle's screens join the place map and its menu presses look like walks, so the planner wanders into fights it cannot tell apart from the overworld and stays on Route 1 (Bulbasaur reaches level 13–14 grinding there). The battle fact is one AUTOMAT reads off the screen at 98.7%; the crutch left is the macros, which a middle arm (flag kept, `--no-macros`) would test.

## Stage 8f: own battle reading, no macros (`--no-macros`)

Six seeds, 60k options, latent map and reader, goal Viridian:

| | reached | goal step mean (median) | whiteouts | place map F1 |
|---|---|---|---|---|
| no macros | 4 of 6 | 49,355 (39,484) | 0–21 | .57–1.0 |
| macros (seeing) | 6 of 6 | 37,054 (36,842) | 6–11 | .96–.997 |

Learning what to press in a battle from plain presses costs it: more whiteouts on the seeds that fight (21, 19), and the two that avoid fights (5 and 33 battles) never go north. The map suffers on the seeds that white out most (F1 .57, .80): repeated teleports to Pallet blur the place map. The macros stay for now; what would let them go is a reward for winning that it can feel (the drives' faint risk is the only battle outcome it learns from now). Battle results are not logged to events.json yet (only kind, step, map).

## Stage 9: the deep end and the peel ladder, with sleep as a policy

Power-on start, screen reader and latent places, goal Viridian, 100k options, seeds 0-2.
Each rung adds one piece; each runs awake and with `--sleep` (floor 2 bits, let go 0.3).

| rung | adds | awake | sleep |
|---|---|---|---|
| L0 deep end | raw buttons only | 0/3 (2-4 maps) | 0/3 |
| L1 walk | walk options | 0/3 (2 maps) | 0/3 (36-43 sleeps) |
| L2 planner | frontier planner | 2/3 | 3/3 (49-60k steps) |
| L3 drives | faint risk, heal places | 0/3 | 2/3 |
| L4 full | battle macros | 2/3 (fastest 31k) | 1/3 |

10 of 30 reached Viridian (4 awake, 6 asleep).

- The deep end stays noisy (2-6 bits a step) but never turns that into progress.
- Walking without a planner falls straight into the dark room: 0.6-1.4 bits, flat, two maps.
- The planner is the one piece that matters: 0/6 to 5/6.
- Four runs (L3, L4) froze at 0.02 bits on 4 maps. Two of them slept 59 and 38 times and stayed frozen: this sleep lets go of counts but wakes into the same loop. Sleep needs to change the policy on waking, not only the memory.

## Stage 10: the flip (pressure until it gives way)

Same setup as stage 9 plus `--jepa runs/jepa5/jepa.pt --audio`. A flip replays the most
surprising episodes, prunes 30% of walls (oldest first) and skills (lowest gain), fades counts.
Senses pressure: sum of (sense z - 1)+. Boredom pressure: sum of (2 bits - surprise)+, and the
harness (planner, walk options, macros) is off for 2,000 steps after each flip. 100k options.

| rung | senses: maps, goal | boredom: maps, goal |
|---|---|---|
| L1 (no planner) | 2, 2, 2; 0/3 | 6, 6, 6; 0/3 |
| L2 (planner) | 6, 6, 4; 0/3 | 6, 4 (s0 stalled at 9h51m, stopped); 0/2 |
| L4 (full) | 5, 6, 6; 0/3 | 6, 6, 6; 0/3 |

0 of 17 reached Viridian, against 5 of 6 for the same rungs in stage 9 without flips.

- Pruning walls every ~1,000 steps breaks the planner's map faster than it is rebuilt.
- Senses pressure is not silent in a still room: the z-score adapts to the room, so ordinary
  noise above z = 1 still fills the pile about every 1,300 steps. Four senses runs went flat
  (0.0-0.9 bits) and flipping never brought them back.
- Boredom keeps surprise high (2-12 bits) and reaches 4-6 maps at every rung, the bare one too.

Timescale bands (`automat game bands`, 47 runs): gate B fails everywhere (asymmetry within about
0.03 of the shuffled control). Gate A holds in 11 of 47. In every L1 run rho is negative: in a
dark room the slow bands take in their structure first and the fast ones keep churning.

## Stage 11: theory tests on 47 recorded runs (CPU)

Gates were fixed before scoring (commits 954ae48 and 2d392af).

**Core loop** (`automat game theory-tests`): senses settled by precision weighting versus the
loudest z-score, late event AUC. Settled wins 22 of 47 runs, mean gain -0.069. Gate fails; the
loudest sense stays. It wins small in dark-room runs and loses big (-0.15 to -0.47) elsewhere.

**What precedes discovery** (84 first entries to a map, 1,410 random windows):

| signal | pooled AUC | runs above 0.5 | passes |
|---|---|---|---|
| flat learning | 0.22 | 17% | no |
| sense spike | 0.47 | 44% | no |
| slaving loss | 0.56 | 67% | no |

No signal passes. Flat learning is far below chance: the 2,000 steps before a discovery show more
change in surprise than random windows, not less. Discovery comes while it is still learning, not
out of staleness. Caveat: the measure is the size of the change, so rising surprise on the way
into new ground counts too.

**Latent spectra** (jepa1, jepa3, jepa5 on jepa5's 7 training runs, 387k steps): C2 holds (the
slowest 10% of dimensions read map, battle, text at .42/.93/.93 against .39/.74/.81 for the
fastest; linear SFA .49/.94/.91). C1 fails (p90/p10 slowness 1.41, bimodality .51) and C3 fails
(no dimension under 0.1 in any JEPA). Slowness lives in directions of the latent, not in single
axes. No wrapping dimensions.

## Stage 12: the theory's flip and a learned flip, with the planner on

Planner rung, seeds 0-2. Retarget with the unseen-exit prior (359cdeb) fired 5, 7 and 1 times;
the learned flip (030dad7) left 0, 29 and 6 times. Every run was identical to no flip, step for
step. Each flip picked the nearest frontier with an untried exit, which is where the planner was
already going: with the planner on, the planner is already the flip. The learned flip also
learned mostly "stay", because staying and leaving earned the same (same path). Next: test the
flips with the planner off, where a flip's target is the only thing that moves it.
Grounding (stage 10 batch): walls from pixels alone at precision .96-.999, recall .96-.99;
no body found (a blocked press changes nothing on the captured screen).

## Stage 13: flips with the planner off

Walk options, no planner, no drives, no macros; seeds 0-2.

| | maps | goal | surprise |
|---|---|---|---|
| no flip | 2, 2, 2 | 0/3 | flat at 0.5-2 bits (dark room) |
| retarget (theory, hand-set theta) | 2, 2, 2 | 0/3 | never fired: flat-learning counter keeps resetting |
| learned flip (030dad7) | 6, 6, 6 | 0/3 | 2-8 bits, then frozen at 0.0 from 20k-152k steps |
| learned flip + led give-up (7418157) | 6, 6, 6 | 0/3 | 1-8 bits to the end, no freeze |

The freeze was led mode pressing one believed move into a wall forever (a move seen from an
aliased place, never forgotten by default). With the give-up (12, 44, 27 times) it roams Red's
house, Pallet, Blue's house, Oak's lab and Route 1 (reached at 11.5k-18k steps) but never goes
further: every frontier's gap is about the same, so leaving does not favour the edge of the known
world. In the "learning, rose recently" state leave tends to beat stay (624 vs 360, 527 vs 253 on
two seeds); in the "learning, rising now" state stay wins.

Screen text (reader2, `--read battle,hp,text --story-signal surprise`) at the same setup: the same
6 maps, battle agreement .95-.98: dialogue comes off the harness at no cost. Leaving for the
least-visited frontier (7369020) kept surprise higher and pulled one control run out of a 138k-step
low stretch, but still never passed Route 1 (9 of 9 runs). Leave beats stay in the "learning, rose
recently" state in 8 of 9 runs.
