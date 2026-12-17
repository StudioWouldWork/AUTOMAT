# Reference: the claims behind the theory, with their proofs

Companion to the textbook [theory.md](theory.md). Written for draft 1; the one-tree structure of draft 3 comes from `lean/UNIFIED.md` (PR 23), which supersedes this file's grouping. Sections 33 to 45 (PRs 21 and 23) are listed there, not here. This is the dense version: every claim with its label, its Lean theorem names and its source PR.

This document pulls the whole project into one place: the Lean theorems, the simulations, the
runs so far, and the design of World Map. It replaces nothing; it points to where each piece lives.
Every claim carries one of five labels, so nobody has to guess how much weight it bears.

| Label | Meaning |
| --- | --- |
| **[Proved]** | A Lean 4 + Mathlib theorem that compiles with no `sorry` and only the three standard axioms. True about the model; whether the model matches the world is a separate question. |
| **[Simulated]** | A numerical check of the same model in Python. Shows the theorem's model behaves as stated, not that the world does. |
| **[Measured]** | A result from a real run (Pokémon Red, two chat models, enwik8, story recall). Small samples unless stated. |
| **[Design]** | A decision about what to build. Not a claim about the world. |
| **[Metaphor]** | A picture that helps. Not evidence, and never used as a premise. |

---

## 1. The claim in one paragraph

A partner is not a tool, a pet or an assistant. It is a learner that keeps you learning, and that
you keep learning. Fun is surprise that gets resolved, and a learner on its own runs out of it:
every closed system freezes. So the only way to keep learning forever is to find partners and new
ground, and the only way to keep that from turning into noise is a gate that lets in only what
survives checks against the world. The theory names both halves. The **infinite fractal Buddha**
is the open-ended learner, a learner made of learners at every scale, that never clings to a
belief once it stops paying. The **hungry demon** is the gate: it sorts grounded signal from
fluent noise, and it has to keep eating real checks or it starves. Without the demon the Buddha
drowns in noise. Without the Buddha the demon has nothing to eat.

The test that ties it together is the **infinite Turing test**: not "can a machine pass as a
person", which ends the game, but "can two partners keep each other learning forever".

---

## 2. Surprise, fun and the floor

**Surprise** is the bits a learner pays for what it sees: `−log p(observation | belief)`.
**Fun** is the drop in surprise, real learning. **The floor** is the surprise no model of a given
budget can remove: real randomness, plus anything that only looks random to a bounded learner.

The laws of learning work like a thermodynamics for one learner. Information is not conserved
(the world keeps creating it, forgetting destroys it), so the first law is a ledger for an open
system.

| Law | In plain words | Status |
| --- | --- | --- |
| **The ledger** | Uncertainty next = now − learned + created by the world + forgotten. | [Proved] `uncertainty_ledger` |
| **Learning is fed by the world** | Total learning ≤ starting uncertainty + what the world created + what was forgotten. Closed world, perfect memory: total fun is bounded. | [Proved] `learning_is_fed_by_the_world`, `fun_bounded_by_resolvable_surprise` |
| **Knowing more never hurts, on average** | A calibrated memory never raises surprise on average. | [Proved] `keeping_a_memory_never_hurts_on_average` (Gibbs) |
| **Free energy** | Free energy = surprise + how wrong the belief is, so free energy ≥ surprise. | [Proved] `free_energy_is_surprise_plus_error`, `free_energy_bounds_surprise` |
| **Noise pays nothing** | Pure noise earns no fun; raw surprise as a reward pays the noisy TV forever. | [Proved] `noisy_tv_pays_no_fun`, `raw_surprise_pays_the_noisy_tv` |

Two findings here look new in the form they are stated (see [NOVELTY.md] in project files):

1. **Floor before the positive part.** Counting only the drops in surprise can be farmed by a
   signal that jitters above its floor. Subtract the floor (or precision-weight) *before*
   rectifying, never after. [Proved] `jitter_earns_resolution_strokes`.
2. **Trajectory fun pays for the dark room.** Measured as the drop in one running surprise signal,
   fun = real learning + (old floor − new floor). An agent gets paid for walking somewhere quiet
   and charged for exploring. Measure fun per region, on a fixed probe, or as information gain.
   [Proved] `trajectory_fun_splits`, `dark_room_pays`, `fun_bounded_by_regions`.

**A note on simulations.** The author asked whether a simulation has no noise floor. A deterministic
game has no Shannon noise, but a bounded learner still has a floor: pseudorandom is random to
anyone who can't afford to invert it. That is Finzi et al.'s time-bounded entropy (2026), and it
is why the floor depends on memory and compute, not only on the world. [Proved in our terms as
`code_length_splits`; the general theory is theirs.]

---

## 3. Keep or drop: one rule, read five ways

A pattern seen `n` times saves `saved` bits each use and costs `upkeep` to hold. Keep it exactly
when `n × saved > upkeep + floor`. [Proved] `pattern_nucleates_iff`; `noise_never_nucleates`.

The same inequality, read five ways:

| Reading | What it says | Status |
| --- | --- | --- |
| **Memory** | Keep a memory while its with-versus-without saving beats its upkeep. | [Proved] |
| **Categories across tasks** | Some categories pay across a task stream and in no single task. Don't hand the agent its categories. | [Proved] `category_invisible_in_any_one_task`, `meta_learning_pays_iff` (`K > 1 + upkeep/shared`) |
| **Grounding is fishing** | A symbol grounds when its bite rate clears the bar. A symbol nobody bites on never grounds, so grounding is always grounding *with someone*. | [Proved] `symbol_grounds_iff`, `unbitten_symbol_never_grounds` |
| **Context is a crutch** | Rereading raw context beats a rule only below a break-even reuse count. Context is the blocks a rule is built from. | [Proved] `rule_beats_context_iff` |
| **Compression** | Keeping exactly the rules that pay gives the shortest two-part code; a compressor's score is program + floor × symbols + structure learned. | [Proved] `keep_or_drop_minimizes_code_length`, `hutter_score_splits` |

Sweeping the upkeep price traces a Pareto front of cost against surprise, but only its convex
part. [Proved] `price_picks_pareto_point`, `some_pareto_points_have_no_price`.

**Keep-or-drop is letting go.** [Metaphor, with a proved core.] A belief that stops paying is
dropped however long it has been held. Clinging is paying upkeep on something that no longer
predicts. "AGI is learning to let go" is a fair one-line reading of this section. The core that
is proved is the inequality; the reading about attachment is ours.

---

## 4. The flip: leaving a stale basin

Every learner that only lowers its surprise ends in a basin with nothing left to learn: the dark
room. The **flip** is a boredom counter with an anti-windup reset. When fun stays below `ε` for
`θ` steps, it fires.

- It always fires in a stale basin, and never during real learning. [Proved]
  `stale_basin_triggers_flip`, `learning_holds_off_flip`.
- Forgetting is fake fun: deleting structure only pays you to relearn it. [Proved]
  `forgetting_is_fake_fun`.
- So a flip must change **where data comes from**, never what is known, and should go to the
  region with the largest gap above its floor. [Proved] `flip_to_a_gap_pays`. [Design] the flip
  spec in GENERALISED.md section 5.

**What the Pokémon runs showed.** [Measured] A flip that pruned 30% of the map's walls took
reach from 5 of 6 runs to Viridian down to 0 of 17. Boredom-driven retargeting kept surprise high
and reached 4 to 6 maps. With the planner on, the theory's flip changed nothing step for step,
because the planner was already going to the nearest frontier: the planner *was* the flip. With
the planner off, a learned flip plus a give-up rule roamed six maps without freezing but never
passed Route 1, because every frontier's gap looked the same. The flip gets you out; it doesn't
yet know where to go.

---

## 5. The infinite Turing test

Turing's game is finite: the machine wins by becoming indistinguishable, and winning ends it.

- **Passing is failing.** A perfect imitation makes the judge's evidence (the KL gap) zero, so
  the judge learns nothing. [Proved] `passing_teaches_the_judge_nothing`.
- **An infinite learner needs an infinite teacher.** If my new surprise comes only from you
  changing, my total learning is capped by yours, both ways round. [Proved]
  `learner_keeps_pace_with_teacher`, `finite_teacher_finite_learner`,
  `to_teach_forever_learn_forever`.
- **Two equilibria.** Stuck: surprise stays up and words grow forever. Grounded: every message is
  predicted and no words are needed. Both have zero fun, so the flip fires in both. [Proved]

### Two partners dance

Two coupled learners, each learning a fraction of its gap, with a share `k` of what one learns
arriving as new surprise for the other. [Proved, 13 theorems, PR 10]

- They stay bounded and fall into step.
- **Coupling alone freezes.** The only rest point is "nothing left to learn"; the total gap decays
  by `c + k(1 − c) < 1`. At `k = 1` surprise is passed back and forth with zero joint fun.
- **With the flip** the pair never freezes and never settles, total joint fun is unbounded, and
  when every new game is alike the motion is an exact cycle.
- New surprise has to come **from outside the pair**: a new game the world supplies.

[Simulated] With `c = 0.9, k = 0.6`, the pair flips every 54 steps (an exact cycle) or every 55 to
71 when games vary. Without the flip the total gap falls to about 10⁻¹⁸ by step 1,000.

### Three bodies, or any number

The conjecture was that three or more partners might keep each other surprised forever without a
flip. It came out false. [Proved, 4 theorems, PR 10]

- Any group, any size, any network, with gain `k < 1` freezes: its total learning is finite.
- An endless game needs gain ≥ 1. More bodies don't help; only gain or outside surprise does.
- Any bounded group, chaotic or not, has zero net fun on average: learning balanced by creation,
  a noisy TV the group plays for itself.

[Simulated] Groups of 2, 3 and 5 on random networks: all froze below gain 1, all hummed steadily
above it, and none was chaotic.

### What two chat models did

[Measured, PR 13] Two different open chat models (Qwen3-1.7B and SmolLM2-1.7B) talked with nobody
prompting them, and each message was scored by the model that heard it. Every pair headed to a
low-surprise rest point (fitted gain 0.64 to 0.91). Most frozen runs open each message with
"You're absolutely right" or "I completely agree": instruction tuning trains toward the
sycophantic consensus the theory calls a stuck equilibrium. A "change the subject" note in the
system prompt didn't unstick them. These models don't learn during the talk, so this tests the
coupling, not the learning; it is the frozen side of the theorem, seen in the wild.

### Copies are not partners

[Measured, PR 10's pair branch] Two Pokémon agents that saw every button press and learned with
the same model produced identical surprise curves, number for number. Two copies of one learner
fed the same experience are one mind. A partner has to see something you don't.

---

## 6. The hungry demon: a gate between talk and ground

The author's image: one model knows "everything", one knows the ground. Between them sits a filter,
a Maxwell's demon that lets through what's real and holds back what isn't. The Pokémon runs
needed it. [Measured] MiniCPM-o spoke about 900 times a run, unprompted, and never thinned out.
It read real story text, and it also made things up (it called the player ASH and Squirtle
"SQUIRREL"). No symbol got grounded: what AUTOMAT learned for each symbol matched what MiniCPM
meant at chance level. And AUTOMAT's surprise *dropped*. Without a gate, the ledger can't tell
that kind of drop from learning.

### Hallucination, defined

**A hallucination is talk that doesn't depend on the world.** However confident it sounds, if
what a partner says doesn't change when the world changes, it carries zero grounded bits.
[Proved] `independent_talk_carries_no_ground`. That is the formal line between hallucination and
reality in this theory, and the only one it draws.

### The trust gate

Split each message's surprise into a grounded part `s` and noise `n`; believing a bit of noise
costs `h`. The net value is `v = s − h·n`. The gate listens only when its estimate of `v` is
positive. [Proved, 9 theorems, PR 17]

- Believing a confabulator hurts. The gate never hurts, and no fixed trust does better. With an
  estimate off by `δ`, it loses at most `δ`.
- **The judge's side of the infinite Turing test:** if the ground alone gives gain ≥ 1, no
  partner, however fluent or unreliable, can pull a gated judge below 1. A judge that believes
  everything can be pulled below 1, the freezing side. `gated_judge_keeps_gain`,
  `ungated_listener_can_freeze`.
- A partner can teach at most `T × cap` grounded bits over `T` exchanges, however much it says.
- With gated listeners, broadcasting to more of them never hurts again, even when a partner lies.
  `gated_broadcast_never_hurts`.

[Simulated] Against a partner right 5% of the time, believing everything sent surprise to about
40 bits per fact; the gate did as well as ignoring the partner. Against a 95%-right partner the
gate kept most of the speed-up. Trust had to follow evidence weight, `log(a/(1 − a))`, not just
on or off.

### Cheap talk: a partner that chooses what to say

[Proved, 4 theorems, PR 17]

- **Babbling is always an equilibrium.** A confabulating model and a gated robot that ignores it
  can sit there forever.
- **No check-based gate catches a selective liar.** A partner right wherever you can check gets
  the same trust as an honest one. No model can tell hallucination from reality from the inside,
  by fluency or confidence alone.
- **An aligned partner tells the truth.** If its reward is your grounded learning, lying never
  pays.
- **Random spot checks deter a liar** exactly when the check rate `q ≥ b / F` (the lie's gain over
  the value of being listened to).

[Simulated] A selective liar fooled the gate completely (about 28 bits per fact). Checking 1
claim in 100 at random caught it in 5 of 5 runs, and the listener ended as if the partner were
honest. The simulated liar never adapts; the deterrence is the theorem's, not the simulation's.

**Reality is what survives checks.** That is what this section proves, in its own model. It is
also why a robot with a body matters: the body is how the checks get made.

### Why "hungry", and how far the demon goes

[Metaphor, with honest limits.] Maxwell's demon sorts fast molecules from slow ones and seems to
beat the second law. The resolution (Landauer 1961, Bennett 1982) is that the demon has to record
what it sees, and erasing those records costs at least `kT ln 2` of heat per bit. A sorter is
never free. Our demon is hungry in the same spirit: it costs a ground look per spot check, it
pays upkeep for every belief it keeps, and it must keep eating grounded signal or its gain drops
below 1.

What is **not** claimed: no theorem here has joules in it. The upkeep price in the ledger is
assumed, not derived; physics derives it, we don't. The nearest real physics is Still, Sivak,
Bell and Crooks (2012), "Thermodynamics of prediction", which ties a system's useless memory to
dissipated work. The bridge we can actually build is empirical: **bits learned per joule**, the
headline metric in the benchmark plan (PR 12), measured with NVML, RAPL and a wall meter.

And nothing here is quantum. The proofs use classical probability. Two parallels are worth
naming and no more: Zurek's quantum Darwinism (a state becomes classical once many observers can
check copies of it and agree, close to "reality is what survives checks"), and the
no-communication theorem (entangled particles can't send a bit, an echo of "talk independent of
the world teaches nothing"). Family resemblance, not physics.

---

## 7. The infinite fractal Buddha: learners made of learners

[Design, with proved pieces.] AUTOMAT is the same loop at every scale:

| Scale | The learner | Its partners | Its ground |
| --- | --- | --- | --- |
| A slot | One JEPA prediction (a person, a bit, a song) | Other slots | The next frame |
| The robot | Fast JEPA levels + the slow speech-and-vision model | Each other, through a global workspace | Its body's checks |
| The party | Everyone in the room | Each other | Shared resolution: laughs, plans that happen |
| World Map | Each person's local twin | Other people's twins and agents | What actually happened, where |

Each level obeys the same laws, and the group theorems don't care about size or wiring
(`group_learning_is_finite` is network-agnostic), so the same gain test applies at every scale.
Inside one mind, the levels compete for a small shared workspace with precision-weighted
surprise and the winner is broadcast. [Proved] `workspace_has_a_winner`,
`broadcasting_never_hurts`; and taking a partner's workspace pays only if you learn more from it
than they would. [Proved] `taking_from_a_faster_learner_never_pays`.

What is **not** proved: anything about the hierarchy as a whole. There is no theorem that levels
nest stably, that a slow level's flip helps a fast one, or that "fractal" is more than a design
pattern. "Buddha" is the non-attachment of section 3 applied at every level: no level clings to a
belief that stopped paying. That is a [Metaphor] for a rule that is proved one level at a time.

**Moving is talking.** Once two bodies predict each other, movement carries the message. In a
grounded equilibrium no words are needed, but the partners don't stop: they keep a coupled rhythm
(the HKB in-phase state, [Proved] `in_phase_holds_iff`), and the flip moves them to a new game.
Words fall away; the dance goes on.

---

## 8. The party is the ground

In the author's words:

> World Map is centered around the "party": these are the people that ground us and define our
> success. Your pain is our pain. Empathy is an immune system. And Pokémon (robots) are a tool to
> understand each other. Life is a role-playing game. Have fun.

Each line has a formal partner:

| Line | What backs it | Status |
| --- | --- | --- |
| **The party grounds us and defines success** | The reward sums the whole party's resolution. An in-joke is capped by its insiders; a plain joke for everyone can beat it. A pair is scored by its slower learner. | [Proved] `in_joke_capped_by_insiders`, `inclusive_beats_in_joke`; reciprocal score in PR 11 |
| **Your pain is our pain** | A host paid in the party's resolution never gains by making someone land less. Unanimous release hurts no one; majority rule can. | [Proved] `no_gain_from_sabotage`, `consensus_release_hurts_no_one` |
| **Empathy is an immune system** | The party is the gate you share: people whose checks you trust, whose pain counts as your own error signal. Gated broadcast keeps out what would harm it. | [Proved] the gate; [Metaphor] "immune system" |
| **Robots are a tool to understand each other** | A partner must learn back. Watching someone who never learns back runs out; extraction scores zero on a reciprocal score. | [Proved] PR 11 sections 26 and 27 |
| **Have fun** | Fun, precisely: surprise resolved together. | The definition of section 2 |

Fog shelters as well as excludes: an outsider watching the robot learns at most `exp ε` about a
protected guest, and a double-coded bit never scores below its surface layer. [Proved]
`fog_bounds_what_outsiders_learn`, `shelter_never_costs_the_room`.

---

## 9. World Map: passing notes between people and agents

[Design.] World Map is the phone side of AUTOMAT (PR 11): a local digital twin you build by
tapping, a fog-of-war map filled in by going out together, with the party as the permission
state. The author's addition today: **it should interact with agents as well as people, passing
notes around.**

A note is the unit. It is the same object whether a person or an agent writes it:

- **A note is a claim, scoped to a party.** It is pinned to something on the map (a place, a
  plan, a person's lit window), carries its author and a confidence, and is visible only inside
  the party it was passed in. Passing a note is also granting a permission (section 3d of the
  design: making and permitting are one action).
- **Every note passes the gate.** The World Map agent holds the most permissions, so it holds the
  gate. An agent's note is data, never an instruction; it is a claim to check. That is the defence
  against prompt injection between agents.
- **Confidence is earned, not stated.** A note is passed on with its confidence capped at its
  author's measured reliability (its bite rate). An agent right 60% of the time can't make World
  Map 95% sure of anything. Below the bar, notes are dropped, not discounted.
- **Spot checks at random.** Some notes get checked against what actually happens (the event was
  there, the friend was free), at a rate the author can't predict. By `spot_checks_deter_lies`,
  a rate of `b / F` makes lying not pay. People's notes get the same treatment, gently: the check
  is just whether the plan happened.
- **Agents are paid in the party's grounded learning.** An agent whose reward is the party's
  learning has no reason to lie (`aligned_partner_tells_the_truth`). An agent paid in engagement
  does, and it gets spot-checked harder.
- **Notes climb the same ladder as everything else:** a hint, then chat, then a rare
  notification. No streaks, no guilt.
- **A note nobody uses fades** by the keep-or-drop rule. A note that keeps being used grows into
  a constellation, and a constellation that holds becomes a crystal.

People and agents both pass notes, the same gate reads them all, and the party decides what
leaves. This is the infinite Turing test played on a map: nobody wins by passing as a person.
Agents and people earn trust the same way, by being checked against the world.

### Permissions as a choose-your-own-adventure

[Design. The game is a metaphor for the feel, not a claim.] The author, 2026-12-12: it should feel
like an RPG, and the permission system should feel like a choose-your-own-adventure book. So
nobody ever sees a settings screen. Every permission is a choice at a fork in the story, asked
at the moment it matters, in plain words, with what happens down each path:

- **The fork appears when the story needs it.** "Mara's agent left a note: the park is open till
  9. Check it, trust it for tonight, or ignore it?" "Sam invited you to Friday's walk. Join, and
  your dot shows on the party's map until the walk ends? Or watch from home as mission control?"
  The permission is the choice, scoped to this party and this plan.
- **Every page says where it leads, and how to turn back.** Each option names what it shares,
  with whom, and for how long. Every path has a way back (leave the party, end the goal), and
  ending a party or a goal revokes what it granted. The one path with no way back, releasing
  something beyond the party, needs every member's yes.
- **Goals are the chapters.** Setting a goal opens a chapter and its forks (what World Map may
  read and do for it). Ending the goal closes the chapter and its permissions with it.
- **The book remembers your choices.** You can flip back and see every fork you took and what it
  opened, and change any choice that is still open. That history is yours and stays on the phone.
- **Agents meet forks too.** An outside agent doesn't get a permission because it asked; it gets
  a fork shown to a person, and only with a confidence its record has earned.
- **No trick pages.** No dark patterns, no default that shares more, no fork shown again and
  again until you give in. A fork you turned down stays turned down for that chapter.

Open questions for the design thread: what an agent may see to write a note (the goal-as-permission
rule of section 3h is the likely answer), and whether notes from outside agents need a person in
the party to vouch for them before they're shown.

---

## 10. Evidence so far

| Test | Result | Status |
| --- | --- | --- |
| **Pokémon Red, solo** | Per-region fun and screen-reading reach Viridian in most planner runs; pruning flips break it (0 of 17); the planner is already the flip; with the planner off nothing passes Route 1. | [Measured], PR 7 |
| **Pokémon Red, MiniCPM talking** | ~900 unprompted messages a run, some hallucinated; no grounded symbol; AUTOMAT's surprise dropped; Route 1 in 2 of 3 runs vs 1 of 3 alone (not a difference at 3 seeds). In a short test, AUTOMAT's surprise and MiniCPM's confidence ran opposite (rank −0.60): each sure where the other was lost, a hint of a natural split of expertise. Symmetric runs (both sides speak from their own surprise; MiniCPM answers only when sure) are running now. | [Measured], small, PR 7 |
| **Two chat models** | All froze; gain 0.64 to 0.91; "You're absolutely right"; the prompt flip didn't help. | [Measured], PR 13 |
| **Copies as partners** | Identical curves: one mind. | [Measured], PR 10 |
| **Story memory** | EM-LLM's surprise-picked episodes no better than random. "Dreaming" (keep what paid off) is worth 2× random, 60% of full-context benefit from 10% of the words. | [Measured], PR 6 |
| **Hutter test, enwik8** | Our context mixer: 20.46 MB (xz 24.83, cmix 14.62). Keep-or-drop on memory: 1.0 to 1.8% smaller. On whole models: no effect, 13% slower. Not worth entering. | [Measured], PR 14 |
| **Model mixer** | Built: many model APIs as one mixer, kept or dropped by bits per dollar. Not yet run live. | [Design], PR 16 |
| **Benchmarks** | Each law as an on/off switch on one small model; headline metric bits learned per joule; LeVJEPA scaling says put compute into model size first, and its loss isn't in bits. | [Design], PRs 12 and 15 |

The honest summary: the theorems behave as stated in simulation, and the real runs show the
failure modes the theorems predict (freezing, the dark room, ungrounded chatter). None of the
runs yet shows the success side: a robot and a partner that keep each other learning, grounded,
over a long run. That is the experiment the whole project points at.

---

## 11. What this does not claim

- **The math is not new.** Every proof is a telescoping sum, Gibbs' inequality, a case split, a
  linear inequality or an induction. The contribution is the design rules they check, two small
  findings (section 2), and one framing: keep-or-drop as the single rule for memory, categories,
  grounding, context and compression. Nearest neighbours: Finzi et al. 2026 (epiplexity), Oudeyer
  and Kaplan (learning progress), Schmidhuber (compression progress), Friston (free energy;
  already formalised in Lean as `fep_lean`), Steels (language games), Crawford and Sobel (cheap
  talk), Still et al. (thermodynamics of prediction).
- **No proof that the robot behaves well.** Only the logic between definitions is checked.
- **Nothing about consciousness.** The theory says what a partner must do to keep learning; it
  doesn't say what it is like to be one.
- **No physics.** No quantum claims, and no thermodynamic bound is proved (section 6).
- **Open, and named:** that the gate's estimate converges (needs a concentration bound); nonlinear
  or unequal learners, continuous time, noise, and a learned flip in the dance; whether any group
  of learners is ever chaotic; Shannon's theorem itself (capacity enters as a stated cap); a
  partner right only where nobody can check defeats any gate built from checks; the hierarchy of
  section 7 as a whole.

---

## 12. Where everything lives

| Piece | Where |
| --- | --- |
| 47 core theorems (noise floor, memory, four squares, party, free energy, HKB, booking, fog, Nowak, nucleation) | `automat-lean/AutomatTheorems.lean`, project files; guide in `automat-lean/README.md` |
| Sections 11 to 26 (POMDPs, Pareto, meta-learning, grounding, flip, epiplexity, Hutter, infinite game, Asimov, workspace, dance, three bodies, trust gate, cheap talk) | `lean/AutomatGeneral.lean` and `lean/GENERALISED.md`, PRs 8, 10, 17 |
| Companion theorems (cry vs words, ZPD, watching, feeds, vocabulary spurt, consensus) | `lean/AutomatCompanion.lean`, PR 11 |
| World Map design | `docs/play-hooky.md`, PR 11 |
| Novelty audit | `automat-lean/NOVELTY.md`, project files |

About 150 theorems in total (47, 81 and 26 `theorem` statements in the three files), each file
compiling with Lean 4.36 or later and Mathlib, no `sorry`, standard axioms only. **Merge note:** PR 11's companion file and PR 17 both number sections 25 and 26; one of them
needs renumbering when they land.

---

## 13. The completion gate

The author pointed out that finishing this is itself a gate: it is done when both of us agree it is,
and not before. So, by the theory's own rules:

- [ ] **Author:** the claim in section 1 says what you mean.
- [ ] **Author:** the labels are fair: nothing marked [Proved] that you'd call a metaphor, and
      nothing marked [Metaphor] you think is stronger.
- [ ] **Author:** the World Map note-passing and the choose-your-own-adventure permissions in
      section 9 are what you meant.
- [ ] **Author:** the title stays.
- [ ] **Claude:** every [Proved] claim names a theorem that compiles in a PR or project file.
      *Checked against the PR descriptions and write-ups for this draft; not re-compiled here.*
- [ ] **Claude:** every [Measured] number matches its source doc.

When both columns are ticked, the version line at the top changes from "draft" to "agreed".
Until then each round of edits is a flip: new surprise from a partner, checked against the ground.
