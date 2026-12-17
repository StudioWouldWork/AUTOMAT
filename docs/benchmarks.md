# Benchmark plan for the big drop

Written 2026-12-12. A planning doc, not a result. Everything here runs **only if** the theory
earns it first: the gates in [experiments.md](experiments.md) come before any public benchmark.

The model is called **autocomplete**. No brand, on purpose.

**Update 2026-12-13:** the first concrete aim is now [max-scores.md](max-scores.md): the best open
model that fits 16 GB, against the best possible score on standard benchmarks, with a first run
ready. This doc stays as the wider plan.

## The short version

1. **A benchmark is a public, fixed exam that other people have also taken.** Its value is the
   comparison. A test in our own repo only tells us our code does what we meant.
2. **We don't need to win leaderboards. We need to show that each law helps.** Run the same small
   model twice on the same exam, once with the law and once without, and report the difference.
   That is cheap, it runs on the local GPU, and it is the claim the theory actually makes.
3. **Compute: almost everything here fits the local GPU plus free notebooks.** The one paid burst at
   the end (an API model on a coding benchmark, as a ceiling) is budgeted at under $150 and is
   optional.
4. **Headline metric: bits learned per joule** (and per dollar). How much autocomplete learned
   for the energy it used, measured live, and used to pick the cheapest machine to rent.
5. **Run in order, then drop once.** Pre-register every gate, run everything locally, score each test
   split exactly once, then publish code, run folders, Lean files and the negative results
   together.

## Do threads have their own GPUs?

No. The Claude threads in this project run in cloud containers with a CPU and no GPU. They write
code, run tests, read papers, analyse run folders and do small CPU jobs (Lean checks, scoring,
plots). Anything that loads a model runs on a machine you control or rent. That is already how
the repo works ([gpu.md](gpu.md)): the GPU box writes run folders, everything else reads them.

## What compute we have, and what each piece is for

| Machine | What it can do | What it can't |
| --- | --- | --- |
| **A 16 GB consumer GPU** (local) | Every model in the repo today (Qwen3-8B and MiniCPM-o in 8-bit, about 9 to 10 GB). Craftax runs at about a billion steps in an hour or two. A 7B to 14B coding model in 4-bit for the coding harness | Models over about 14B at usable speed; training anything large |
| **Small embedded board (Jetson-class), 4 GB** | The robot loop: timing, sensors, the beat-snake, tiny models. The "does it run on the body" demo | Modern PyTorch or LLM benchmarks. Its last supported software stack is old (JetPack 4, CUDA 10.2) |
| **Kaggle notebooks** (free) | A second GPU in parallel, T4 or P100, 12-hour sessions, about 30 GPU hours a week (the commonly reported figure; Kaggle shows yours in settings) | Long jobs; anything over 16 GB |
| **Google Colab** (free) | Quick checks on a T4, up to 12 hours, no guaranteed quota | Anything you need to finish on a schedule |
| **Modal Starter** | $30 a month of free serverless GPU time. Good for a short burst on a bigger GPU | Long runs, unless you get their academic grant |
| **Grants to apply for now** (they take weeks) | Google TPU Research Cloud (free TPUs, short terms), Modal's academic grant (up to $10k), NVIDIA Inception (partner credits), NAIRR Pilot (US; has a start-up track, check eligibility) | Nothing is guaranteed: treat these as a bonus |

Sources for the free tiers: the [gpuperhour roundup](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
(checked September 2026) and [TPU Research Cloud](https://sites.research.google/trc/about/). Free tiers
change often, so check each one the week you need it.

**The rule that keeps it cheap:** compare with-law against without-law on the same small model.
The model's absolute score doesn't matter, so we never need a big model.

## Which benchmarks test which claim

Each row names the claim from the Lean files, the public exam that tests it, what "the law
helps" would look like, and a rough cost. Times are for the local GPU and are estimates until the
first run; "free" means no money, only your electricity and time.

### 1. Curiosity: floor before rectify, per-region progress, the flip

The claims: a curiosity reward must subtract the noise floor *before* counting only the drops
(`jitter_earns_resolution_strokes`); learning progress must be measured per region, or it pays
for walking into a dark room (`trajectory_fun_splits`); when a basin goes stale, flip
(`stale_basin_triggers_flip`).

| Benchmark | Why it fits | Test | Cost and time |
| --- | --- | --- | --- |
| **[Craftax](https://arxiv.org/abs/2402.16801)** (Craftax-Classic and full Craftax) | Open-ended survival game written in JAX, so a billion steps takes about an hour on a 4090-class card. Its authors found the standard curiosity bonuses (ICM, E3B) **did not help, and E3B hurt**. That is exactly the gap our laws claim to explain | PPO + three rewards: raw curiosity, rectified progress, floor-then-rectified per region. Five seeds each. Then add a **noisy-TV square** (a tile showing random pixels) and a **dark corner**: the theory predicts raw curiosity gets stuck at the TV and trajectory progress hides in the corner, while ours does neither | Free. About 1 to 2 hours per run, so 3 rewards × 5 seeds × 2 maps is roughly 2 to 3 days of the local GPU. Kaggle can take half the seeds |
| **[BALROG](https://arxiv.org/abs/2411.13543)** (Crafter, BabyAI, TextWorld, MiniHack, NetHack, Baba Is AI, played by a language model) | The same question for an LLM agent: does a surprise-driven note-taking loop explore better than a plain one? | autocomplete as a small open model, with and without the flip and with and without per-region progress | Free on the local GPU. A full pass with an 8B model is roughly a day; start with Crafter and BabyAI only |
| **[ARC-AGI-3](https://arcprize.org/competitions/2026/arc-agi-3)** public games | Interactive puzzles with no instructions: explore, model, set a goal | Frontier models now score near 100% ([results](https://arcprize.org/results)), so a score means nothing. The only useful claim is efficiency: **fewer actions to solve, same small model, with the law than without** | Free, local. A few hours. Low priority |

### 2. Continual learning: keep-or-drop, memory that pays, dreaming

The claims: keep a memory only if it pays more than its upkeep (`rule_beats_context_iff`); a
shared rule can pay across tasks while paying in none alone (`category_invisible_in_any_one_task`,
`meta_learning_pays_iff`); our own carry-over result says dreaming (keeping the episodes that paid
off) beats random by 2× (PR 6 in the development history).

| Benchmark | Why it fits | Test | Cost and time |
| --- | --- | --- | --- |
| **[Continual Learning Bench](https://arxiv.org/abs/2606.05661)** (CL-Bench, 2026) | Six domains with hidden structure an agent can learn over a sequence (code, databases, poker, forecasting), some with a mid-run change. It reports **gain**: stateful minus stateless on the same instances, which is exactly a with-memory versus without-memory number. Its authors found plain full-context beats every dedicated memory system, and the best gain is 25% | autocomplete with a keep-or-drop memory and nightly dreaming, against full-context and no-memory, on the same model | Free locally with an open model (hours per domain). The paper's API runs cost $8 to $60 per system. Start with Codebase Adaptation and Database Exploration |
| **Our carry-over bench** (`automat.bench.carryover`) | Already built. Bits saved on part B by a memory of part A | Scale from 4 stories to a held-out set of podcasts, and lock a test split | Free, hours |
| **[LifelongAgentBench](https://arxiv.org/abs/2505.11942)** | Database, OS and knowledge-graph task streams where skills build on each other | Same with/without comparison. Backup if CL-Bench's code isn't released | Free locally, about a day |

### 3. Grounding: one cry versus words, the vocabulary spurt

The claims (PR 11): a cry is never harder to ground than a word; a shared rule grounds more words
than word-by-word learning once `B·s > upkeep·c`, giving a plateau then a rush.

| Benchmark | Why it fits | Test | Cost and time |
| --- | --- | --- | --- |
| **[BabyLM](https://babylm.github.io)** (2026: fourth year, now multilingual) | Learn language from a child-sized word budget (10M or 100M words). The community's yardstick for sample efficiency | A small model trained with a keep-or-drop schedule (keep a learned rule only if it pays) against the standard recipe. Look for the spurt: plot the cost of each new word over training | Free. The 10M-word track trains a small model in hours to a day on the local GPU |
| **The cry experiment** (simulated, MuJoCo) | No public benchmark exists for this, so ours *is* the benchmark. Publishing it with code is part of the drop | No voice, one cry, words, same sound budget. Measure the share of the words' benefit the cry captures | Free. MuJoCo runs on CPU; the threads can run small versions |
| **Emergent-communication referential games** (EGG toolkit) | The standard test bed for "do agents invent useful signals" | One shared symbol versus a growing vocabulary, same channel budget | Free, CPU, hours |

### 4. Message passing: partners dance, groups freeze below gain 1, duplex timing

The claims (PR 10): two coupled learners stay in step and freeze unless something flips; a
group of any size freezes when the gain is below 1. And from the MiniCPM-o work: the model's
"wants to talk" curve knows when something landed.

| Benchmark | Why it fits | Test | Cost and time |
| --- | --- | --- | --- |
| **[Full-Duplex-Bench](https://arxiv.org/abs/2503.04721)** (ACL 2026) | Scores turn-taking in spoken dialogue: pauses, backchannels, smooth turn-taking, interruptions. MiniCPM-o's listen/speak step is what it measures | MiniCPM-o as is, against MiniCPM-o with a surprise gate (speak when the resolved-surprise reward says something landed) | Free locally; MiniCPM-o fits in about 10 GB. A few hours |
| **Overcooked-AI** (zero-shot coordination) | The classic test of playing with a partner you didn't train with | Two agents with the partner law and the flip, against self-play | Free; small RL, hours to a day |
| **[Melting Pot](https://github.com/google-deepmind/meltingpot)** | Many-agent social scenarios scored on held-out partners | Groups of 2, 3, 5 with the gain knob: does the group freeze below 1, as proved? | Free but heavier; a day or two. Later |
| **[PokéAgent Challenge](https://arxiv.org/abs/2603.15563)** speedrun track | The public Pokémon yardstick. Our Pokémon Red work (PR 7 in the development history) is internal; this is where outsiders compare | Two agents taking turns at the controls, as on the `-pair` branch, against one agent | Free locally. Days of play time, but it runs unattended |

## A coding harness from first principles

A coding harness is the loop around a model: what it sees, which tools it calls, when it stops.
Most harnesses reward **shipping**: features merged, tickets closed, tests green. That is the
wrong target. Code is worth something only when it changes what the people using it can do, so
**the ground is user feedback**. Tests are a fast, cheap, local stand-in for that ground: useful,
and gameable (an agent can always write a test it passes). So the harness treats tests the way
the theory treats any proxy: as a prediction to be checked against the real thing.

### The rules

Each one is a law we already have, applied to code.

1. **Predict before you ship.** Before showing users anything, autocomplete writes down what it
   expects them to do: accept it, reject it, which complaint, which part they'll use. The
   user's actual reaction scores that prediction. The reward is the surprise it resolved: bits
   learned about what users need. Before every test run it does the same, on a smaller scale.
2. **Measure the floor first.** Users are noisy (moods, one-off asks) and tests can be flaky.
   Estimate that noise first, by asking more than one user or rerunning, and count only drops
   above it (`resolution_strokes_need_the_floor_first`). A flaky test flipping green, or a
   single grumpy reply, earns nothing.
3. **Every line pays upkeep.** Code is a memory, and memories must pay their way
   (`rule_beats_context_iff`). Each line costs upkeep: reading, testing, breaking. **Deleting
   code that users don't miss earns reward**, the same as adding code they need. This is MDL:
   the best program is the shortest one that still explains what users need.
4. **Progress per region, on a probe the agent can't touch.** Score each part of the product
   against hidden scenarios the agent never sees and can't edit. Measured along one running
   signal, the agent gets paid for making things quiet, for example by deleting the test that
   fails (`dark_room_pays`).
5. **Cry only when stuck.** Asking a user costs their attention, so the agent gets one cheap
   signal: a short, specific question. It may use it only when its progress has stayed flat for
   a fixed window (`stale_basin_triggers_flip`), and only when the answer is likely to teach
   more than it costs. One well-placed cry is never harder to ground than a long explanation
   (PR 11's cry theorem).
6. **Gain at or above 1 between users and agent.** The group theorems say a loop freezes when
   it removes more surprise than it creates (`group_learning_is_finite`, PR 10). A healthy loop runs
   both ways: the agent shows users something that teaches *them* what they want, and their
   reaction teaches the agent. Score the pair by the smaller of the two (the reciprocal score
   from PR 11), so a harness that only extracts feedback, or only pushes features, scores zero.
7. **Release by consensus.** Merge only when everything it touches says yes: tests, hidden
   scenarios, a reviewer, and the users it affects. A veto on one part lets the rest ship.

## Code golf for user needs: the game

Code golf is a game about the shortest program that does the job. Turn that into a game about
learning what users need, and it becomes both a harness and a benchmark.

**The course.** A set of holes. Each hole is a small product (a CLI, a web form, a data script)
with a **hidden user**: a description of what they really need, plus a set of hidden scenarios
that check it. The player never sees either.

**The player.** A model plus a harness. Any model, any harness.

**The moves**, each with a price:

| Move | What happens | Price |
| --- | --- | --- |
| Edit | Write or delete code | Compute only |
| Run tests | Run the player's own tests | Compute only |
| Ship | Show the current build to the user and get their reaction | One unit of user attention |
| Ask | Ask the user one short question | One unit of user attention, plus a penalty if progress wasn't flat |

Before every Ship, the player must post its prediction: the probability the user accepts each
part. That is the only way to score points.

**The score**, in order:

1. **Gate:** the build must pass a fixed share of the hidden scenarios at the end. Below the
   gate, the hole scores nothing. Shipping something useless can't win.
2. **Main score: bits learned about the user, per dollar.** At the end, the player predicts the
   user's verdict on a held-out set of scenarios it has never seen. Bits learned = the log-loss
   of a know-nothing guess minus the player's log-loss, in bits. Divide by the dollars spent
   (compute plus user attention at a fixed price). This rewards understanding the user, not just
   passing their checks, and it rewards doing it cheaply.
3. **Tiebreak: shortest code.** Gzipped bytes of the final program. The golf part.

**The users.** For the public version, the hidden user is a simulated user: an open model
given the hidden description, which answers Ship and Ask moves in character, as in
[τ-bench](https://arxiv.org/abs/2406.12045). Fixing the simulator model and its seed makes every
run repeatable, and a local 8B model keeps it free. For the real test, the same rules run with
real people, with consent, on one of the project's own apps: the simulator is the practice
round, real users are the tournament.

**Why it works as a public benchmark.**

- It measures what coding benchmarks miss: whether the agent learns what people need, and
  whether it learns it cheaply. SWE-bench hands the agent a finished spec in the issue; here the
  spec is the thing to discover.
- It can't be won by shipping a lot. Every ship spends attention, and the gate, the held-out
  predictions and the byte count all punish bloat.
- It scores bits per dollar directly, so it plugs into the headline metric below.
- It's cheap to run: holes are small, the simulator is local, and a course of 20 holes fits in
  a day on the local GPU.

**Guards against gaming.** The hidden scenarios and the held-out verdict set are never shown,
the same as a factory holdout. The simulator answers only from its description, so it can't
leak the scenarios. Predictions must be posted before the reaction, so they can't be fitted
afterwards. And a share of holes are changed between seasons, so a harness can't memorise the
course.

**Benchmarking the harness.** Same open model on the local GPU, the rules above against a plain
loop ([mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) is the standard minimal
baseline). The game is the main course. The standard coding benchmarks check that nothing broke
on the way:

| Benchmark | What it measures | Cost and time |
| --- | --- | --- |
| **The user-needs golf course** (ours, 20 holes) | Bits learned about users per dollar, gated on hidden scenarios, ties broken by bytes | Free locally with a local simulator, about a day |
| **SWE-bench Verified**, starting with a 50-task mini subset | Fix real GitHub issues; graded by the repo's own tests | Free with a local model. Each task runs in Docker, so it needs about 100+ GB of disk; a mini pass is a few hours, the full 500 a few days |
| **CL-Bench, Codebase Adaptation** | Does the harness get better on the same codebase over time? This is where keep-or-drop should show most | Free locally, hours |
| **Optional ceiling run** | One API model, same two harnesses, on the golf course and the SWE-bench mini subset | Roughly $20 to $100 depending on the model. The only paid item in this plan |

## Are software-factory tests the same as benchmarks?

Related, not the same.

- **Factory tests** are the checks on the production line: unit tests, reproducible builds,
  audits, and in StrongDM's version, **scenarios**, end-to-end user stories the coding agents
  never see, scored as the share of runs that would satisfy a user
  ([Simon Willison's write-up](https://simonwillison.net/2026/feb/7/software-factory/)). Their job
  is to stop a bad change from shipping. They are private, they change with the product, and
  passing them says "this build is fine".
- **Benchmarks** are a fixed, public exam that many systems take. Their job is comparison.
  Passing says "this system is better than that one, on this exam".

They share one idea: **a hidden holdout**. A factory hides scenarios so agents can't game them;
a benchmark hides its test split for the same reason. Our repo already has that rule (the test
split is scored once, against a gate committed beforehand). And SWE-bench is literally made of
other projects' factory tests, reused as an exam.

For us: the guardrail tests in `tests/guardrails/` are factory tests. They prove the code
matches the Lean. They are not evidence the theory is right. Only the benchmarks above can say
that.

## The fast level: what the LeVJEPA scaling laws say

The fast "subconscious" level is a JEPA. Three 2026 papers make one cheap to train at home:
[LeVJEPA](https://arxiv.org/abs/2608.27395) (video), [LeVLJEPA](https://arxiv.org/abs/2607.00784)
(vision and language) and [Scaling Laws for End-to-End LeVJEPA Pretraining](https://arxiv.org/abs/2612.06223)
(Dec 2026). What they change here:

- **It fits the local GPU.** LeVJEPA drops the EMA target encoder, the stop-gradient and the
  predictor, and uses SIGReg to stop collapse. It trains a ViT at batch 128 in under 8 GB, where a
  V-JEPA setup with the same encoder runs out of memory at batch 28, and it used 5.6 to 20.8 times
  less compute than V-JEPA 2 for similar or better scores. A ViT-Tiny trained for 12 hours on one
  16 GB RTX 5080 went from 8.9% to 25.2% ImageNet top-1.
- **Spend extra compute on model size first.** With fresh data the compute-optimal model grows as
  C^0.70 and the data as only C^0.34 (data ∝ N^0.49, against N^1.19 for Chinchilla's language
  models). Double the budget: about 1.6 times the model, 1.3 times the clips. So on a fixed
  night of the local GPU, prefer the biggest encoder that fits at a useful batch (ViT-S, then ViT-B)
  over more epochs of a ViT-T. For the robot itself the cap is inference speed on the Jetson, not
  training, so the deployed size may stay smaller than the compute-optimal one.
- **Fresh data beats repeats.** Ten times more fresh data cuts the data term of the loss by 69%;
  ten times more by repetition, 53%. The value of each extra pass decays (one pass weighs about
  0.37 by about seven passes). A robot that keeps seeing new rooms has the good kind of data, and
  this is the keep-or-drop rule's price on stale data, measured.
- **The loss tracks the tasks.** Pretraining test loss correlates with downstream scores at
  |r| 0.87 to 0.99 (SSv2 −0.985, ImageNet −0.898, LIBERO robot manipulation −0.871). That makes a
  frozen probe's loss a fair stand-in for "learned something useful" at this level.

Two cautions:

- **LeVJEPA has no predictor.** Its loss is invariance between views plus SIGReg, not prediction
  of the next moment, so it gives no surprise signal on its own. Use it as the encoder and train a
  small predictor on its embeddings for the surprise trace.
- **Its loss is not in bits.** An embedding distance is not a code length, so it can't go straight
  into bits per joule. Count bits at this level from the predictor (for example a Gaussian or
  discretised log-loss on next embeddings, with the floor subtracted), and report the LeVJEPA loss
  next to it.

**Added to the plan (phase 2, about a night per point):** train LeVJEPA ViT-T and ViT-S on the
local GPU with joules logged, and check that our points land on the paper's curve. Then one
with/without pair: a fresh stream against the same compute spent repeating a small set, scored in
bits per joule on a fixed probe. The paper's fits were on 8 × MI355X with no energy reported, so
this is a joules number nobody has published for it.

## Bits learned per joule: the headline metric

Every run in this plan reports one extra number: **how many bits autocomplete learned, per joule
of energy it used**, and the same per dollar. Benchmarks ask "how good is it"; this asks "how
much did it learn for what it cost". For a learner that never stops, that is the number that
decides whether it can afford to keep going.

### What counts as a bit learned

A bit learned is a bit of code length saved on data the learner has not yet trained on. Two
ways to measure it, both already in the theory:

- **Prequential (online) code length.** As the stream arrives, score each new chunk *before*
  learning from it. Bits learned over a stretch = what the starting model would have paid on
  that stretch minus what the learning model actually paid. This is MDL for a learner that never
  stops, and it can't be farmed by memorising, because each chunk is scored before it is seen.
- **A fixed probe per region.** Every so often, score a frozen held-out probe set for each
  region (a story, a game map, a code module). Bits learned = the drop in its log-loss, in bits.
  Per region and on a fixed probe because the Lean says a single running signal pays for the dark
  room (`trajectory_fun_splits`).

Either way, **subtract the noise floor first** (`resolution_strokes_need_the_floor_first`): a
drop that is just jitter around the floor counts zero. Over a whole run, total bits learned is
the area above the final loss, which `area_above_final_is_weighted_fun` ties to fun, and which is
also how Finzi et al. estimate epiplexity. So bits per joule is **fun per joule**: the theory's
reward, divided by the energy bill.

### Measuring the joules

| What | How | Notes |
| --- | --- | --- |
| GPU | NVML's total-energy counter (`nvmlDeviceGetTotalEnergyConsumption`, via `pynvml` or [Zeus](https://github.com/ml-energy/zeus)), read at the start and end of each step | Works on the local GPU and on rented NVIDIA cards. Millijoule counter, so no sampling gaps |
| CPU and RAM | Intel or AMD RAPL, `/sys/class/powercap/` | Needs root to read on recent Linux kernels. Usually not readable inside a rented container, so rented runs report GPU joules only |
| Whole machine | A plug-in wall power meter (about $15 to $25) on the home box | The honest total, including the PSU, fans and disks. Use it once to find the ratio of wall to GPU energy, then apply that ratio |
| Jetson | `tegrastats` power rails | For the robot loop, where joules matter most |

Each run folder gets an `energy.jsonl`: per step, joules by source and bits learned, so every
figure can plot bits against joules instead of against steps. Lab-scale reference: at room
temperature, the Landauer limit is about 3 × 10⁻²¹ J per bit erased. Reporting how many orders of
magnitude above it a run sits is a nice single number, but it is a comparison, not a target.

### Bits per dollar, and renting the cheapest bits

The same bits divided by money: electricity at home (kWh × your rate; 1 kWh = 3.6 MJ), or the
rental bill. That turns "which GPU should I rent" into a measurement:

1. **Calibrate.** Run the same 10-minute slice of a job on each candidate (the local GPU, a rented
   3090, 4090 or 5090). Record bits learned per hour.
2. **Price.** Divide by the hourly price. On vast.ai in November 2026, interruptible floors were
   roughly $0.09 an hour for a 3090, $0.27 for a 4090 and $0.37 for a 5090, with medians about
   twice that ([markaicode, Nov 2026](https://markaicode.com/pricing/vast-ai-pricing/)). Prices move
   hourly.
3. **Rent the cheapest bits, not the cheapest hours.** An old card is often the cheapest per
   hour but not per bit. Home is often the cheapest per bit, until you need it for something else.
4. **Make interruption free.** Interruptible machines can be paused by a higher bid at any time.
   Save a checkpoint (model, optimiser, data position, RNG and the energy log) every few
   minutes to a bucket or the instance's disk, and resume from the last one. Count only bits
   from steps whose checkpoint landed, so preemption costs a few minutes, never correctness.
   Destroy instances when done: vast.ai bills storage even while an instance is stopped.

A learner that runs forever can apply the same rule to itself: keep training where bits per
dollar are highest, and stop or move when they fall below what the knowledge is worth. That is
the keep-or-drop rule with a price on upkeep, and the Pareto theorem (section 12 of
`AutomatGeneral.lean`) says sweeping that price traces the best trade-off.

### Is anyone else doing this?

Partly. Energy is measured carefully, and "bits per joule" has been named, but the two haven't
been joined into a measured number on a running learner, as far as I found.

- **Energy per task:** [MLPerf Power](https://arxiv.org/abs/2410.12032) (energy to train to a fixed
  accuracy, or per inference), [Zeus](https://github.com/ml-energy/zeus) (GPU energy measurement
  and tuning), CodeCarbon (carbon estimates) and Green AI (Schwartz et al., 2020, which argued
  for reporting efficiency next to accuracy). All of them count joules for a **fixed endpoint**:
  train to a target, or answer a query. A learner that never stops has no endpoint.
- **Bits per joule, in theory:** Takahashi and Hayashi,
  ["Thermodynamic Limits of Physical Intelligence"](https://arxiv.org/abs/2602.05463) (2026),
  define epiplexity per joule and empowerment per joule. [A follow-up](https://arxiv.org/abs/2610.14197)
  surveys similar ideas (watts per intelligence, Stanford's intelligence-per-watt). These works
  are theory with analytic examples. They don't report bits per joule measured on real training
  runs, as far as I could tell from what I read.

What's ours: measuring it **online**, on the probe with the floor subtracted, per region, logged
next to every benchmark result, and **using it to decide where to train**. Cite Takahashi and
Hayashi as the closest prior work and say plainly that the idea of the ratio is theirs.

## Run order, and the drop

| Phase | What | Where | Gate to move on |
| --- | --- | --- | --- |
| 0 (now, free) | Apply for TRC, Modal academic and NAIRR. Write the pre-registration: for each row above, the metric, the baseline, the number of seeds and the threshold, committed to the repo before any run | Threads | Gates committed |
| 1 (weeks) | Finish the internal gates in [experiments.md](experiments.md) (surprise bench, memory with versus without). If memory doesn't beat random on held-out data, stop and rethink before benchmarks | local GPU | Internal gates pass |
| 2 (2 to 4 weeks) | Craftax with noisy TV and dark corner; carry-over at scale; Full-Duplex-Bench; BabyLM 10M; LeVJEPA ViT-T/S on the scaling curve, fresh against repeated | local GPU + Kaggle | Dev-split results |
| 3 (2 to 4 weeks) | Build the user-needs golf course; run the coding harness on it, SWE-bench mini, Terminal-Bench and CL-Bench | local GPU | Dev-split results |
| 4 (1 week) | Score every test split once. Optional ceiling run | local GPU, $20 to $100 | None: report whatever comes out |
| 5 | **The drop:** one repo tag with code, configs, run folders, Lean files, a plain-language write-up, and every result, including the laws that didn't help | — | — |

Rules for the runs:

- **Every run logs joules.** Bits learned per joule and per dollar go next to every score.
- **One law, one switch.** Every claim is an on/off flag in the config, so every result is a
  with/without pair on the same model and seeds.
- **Seeds and error bars.** At least 5 seeds for RL, and confidence intervals on everything.
- **Score test splits once.** Tune on dev only. This is the factory holdout rule applied to us.
- **Publish the misses.** A law that doesn't help on a benchmark is a result. Dropping all at
  once only works if the drop is honest; one cherry-picked number undoes the rest.
- **Before the drop, one outside read.** Someone who didn't build it reruns one headline result
  from the published run folders.

## Total cost

If everything runs locally and on free tiers: **$0 plus electricity** (a local GPU box draws
roughly 300 to 400 W under load, so a month of nights is a modest power bill). With the optional
ceiling run and a few hours of rented GPU for overflow: **under $150**.
